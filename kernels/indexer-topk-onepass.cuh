// Block selection of Qwen4's sparse attention for prompt batches (HIP build).  Included by indexer-topk.cu.
//
// The radix passes of indexer-topk.cu read every row of scores from memory five times: four passes and the gather.  Here one
// workgroup of 512 threads owns a row and keeps its keys in registers (TILES * 4 per thread, up to 49152 blocks), so the scores
// are read once and the passes only touch shared memory.  The same cells are selected.  Only their order differs: here the ids
// ascend, there the cells above the threshold come first and the cells at the threshold after them.
//
// GGML_QSA_TOPK_ONEPASS=0    off: the radix passes of indexer-topk.cu
template<int TILES>
static __global__ __launch_bounds__(512) void indexer_topk_onepass(
        const float * __restrict__ score, const indexer_topk_extra extra, int * __restrict__ dst,
        const int n_cells, const int n_tps, const int n_blocks, const int k, const int r,
        const indexer_topk_reg * __restrict__ reg) {
    typedef float f4u __attribute__((ext_vector_type(4), aligned(4)));
    typedef int   i4u __attribute__((ext_vector_type(4), aligned(4)));
    constexpr int WAVES = 16;
    const int row = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ int      hist[256];
    __shared__ int      wsum[2][WAVES];
    __shared__ uint32_t st_prefix;
    __shared__ int      st_rank;

    const float * sr = score + (size_t) row * n_blocks;
    const int qlim = indexer_topk_reg_qlim(reg, extra, row, 0, n_tps);
    const int tail = extra.blk_idx != nullptr ? extra.blk_tail[row] : 0;
    const uint32_t key_inf = indexer_topk_float_to_ordered(-INFINITY);

    auto cells = [&](const int b, int & n_in, int & w) { indexer_topk_reg_block(b, r, n_cells, qlim, n_in, w); };

    uint32_t key[TILES][4];
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
        const int b0 = j * 2048 + tid * 4;
        float sc[4];
        int   bi[4];
        if (b0 + 4 <= n_blocks) {
            const f4u x = *reinterpret_cast<const f4u *>(sr + b0);
            sc[0] = x[0]; sc[1] = x[1]; sc[2] = x[2]; sc[3] = x[3];
            if (extra.blk_idx != nullptr) {
                const i4u y = *reinterpret_cast<const i4u *>(extra.blk_idx + b0);
                bi[0] = y[0]; bi[1] = y[1]; bi[2] = y[2]; bi[3] = y[3];
            }
        } else {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const bool in = b0 + v < n_blocks;
                sc[v] = in ? sr[b0 + v] : -INFINITY;
                bi[v] = in && extra.blk_idx != nullptr ? extra.blk_idx[b0 + v] : -1;
            }
        }
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            if (extra.blk_idx != nullptr) { sc[v] += bi[v] < 0 ? -INFINITY : (bi[v] >= tail ? 1e9f : 0.0f); }
            key[j][v] = indexer_topk_float_to_ordered(sc[v]);
        }
    }

    // visible cells are the prefix [0, qlim]; all others carry the -inf key
    const int inv = n_cells - max(0, min(qlim + 1, n_cells));
    uint32_t prefix = 0, mask = 0;
    int rank = k;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) { hist[tid] = 0; }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < TILES; ++j) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                if ((key[j][v] & mask) == prefix) {
                    int n_in, w;
                    cells(j * 2048 + tid * 4 + v, n_in, w);
                    if (w > 0) { atomicAdd(&hist[(key[j][v] >> shift) & 255], w); }
                }
            }
        }
        if (tid == 0 && inv > 0 && (key_inf & mask) == prefix) { atomicAdd(&hist[(key_inf >> shift) & 255], inv); }
        __syncthreads();
        int h = 0, sfx = 0;
        if (tid < 256) {
            h = hist[tid]; sfx = h;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int x = __shfl_down(sfx, off);
                if (lane + off < 32) { sfx += x; }
            }
            if (lane == 0) { wsum[0][wave] = sfx; }
        }
        __syncthreads();
        if (tid < 256) {
            int above = sfx - h;
            for (int w2 = wave + 1; w2 < 8; ++w2) { above += wsum[0][w2]; }
            // the highest bin that reaches the rank; bin 0 when none does
            if (above < rank && (above + h >= rank || tid == 0)) {
                st_prefix = prefix | ((uint32_t) tid << shift);
                st_rank   = rank - above;
            }
        }
        __syncthreads();
        prefix = st_prefix;
        rank   = st_rank;
        mask  |= 255u << shift;
        __syncthreads();
    }

    const int inf_g = key_inf >  prefix ? 1 : 0;
    const int inf_e = key_inf == prefix ? 1 : 0;
    int * out = dst + (size_t) row * k;
    int run_g = 0, run_e = 0;
#pragma unroll
    for (int j = 0; j < TILES; ++j) {
        int n_in[4], w[4], own = 0;   // greater cells in the low half, equal ones in the high half (at most 2048*r cells a tile)
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            cells(j * 2048 + tid * 4 + v, n_in[v], w[v]);
            own += (key[j][v] >  prefix ? w[v] : 0) + inf_g * (n_in[v] - w[v]);
            own += ((key[j][v] == prefix ? w[v] : 0) + inf_e * (n_in[v] - w[v])) << 16;
        }
        int inc = own;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int x = __shfl_up(inc, off);
            if (lane >= off) { inc += x; }
        }
        if (lane == 31) { wsum[j & 1][wave] = inc; }
        __syncthreads();
        int pre = 0, all = 0;
#pragma unroll
        for (int w2 = 0; w2 < WAVES; ++w2) { const int x = wsum[j & 1][w2]; pre += w2 < wave ? x : 0; all += x; }
        if (own != 0) {
            pre += inc - own;
            int gp = run_g + (pre & 0xffff), ep = run_e + (int) ((uint32_t) pre >> 16);
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int c0 = (j * 2048 + tid * 4 + v) * r;
                const int g = key[j][v] > prefix ? 1 : 0, e = key[j][v] == prefix ? 1 : 0;
                for (int c = 0; c < n_in[v]; ++c) {
                    const bool vis = c < w[v];
                    if (vis ? g : inf_g) {
                        out[gp + min(ep, rank)] = c0 + c; ++gp;
                    } else if (vis ? e : inf_e) {
                        if (ep < rank) { out[gp + ep] = c0 + c; }
                        ++ep;
                    }
                }
            }
        }
        run_g += all & 0xffff;
        run_e += (int) ((uint32_t) all >> 16);
    }
}

static bool indexer_topk_onepass_run(
        ggml_cuda_pool & pool, const float * score, const int * cell_blk, const indexer_topk_extra extra, int * dst,
        int n_cells, int nrows, int n_blocks, int k, int r, cudaStream_t stream) {
    static const bool on = []() { const char * e = getenv("GGML_QSA_TOPK_ONEPASS"); return e == nullptr || atoi(e) != 0; }();
    if (!on || nrows < 128 || n_blocks > 49152 || r > 8 || n_cells < k || extra.cell_pos == nullptr ||
            extra.q_col != nullptr || extra.q_pos == nullptr) {
        return false;
    }
    // the layout is checked on the device; reading the verdict back lets a regular cache skip the buffers of the passes
    ggml_cuda_pool_alloc<indexer_topk_reg> reg(pool, 1);
    indexer_topk_regular_check<<<1, 1024, 0, stream>>>(cell_blk, extra.cell_pos, n_cells, r, reg.get(), nullptr);
    indexer_topk_reg host = {0, 0};
    CUDA_CHECK(cudaMemcpyAsync(&host, reg.get(), sizeof(host), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!host.ok) {
        return false;
    }
    if (n_blocks <= 8192) {
        indexer_topk_onepass<4> <<<nrows, 512, 0, stream>>>(score, extra, dst, n_cells, nrows, n_blocks, k, r, reg.get());
    } else if (n_blocks <= 16384) {
        indexer_topk_onepass<8> <<<nrows, 512, 0, stream>>>(score, extra, dst, n_cells, nrows, n_blocks, k, r, reg.get());
    } else if (n_blocks <= 32768) {
        indexer_topk_onepass<16><<<nrows, 512, 0, stream>>>(score, extra, dst, n_cells, nrows, n_blocks, k, r, reg.get());
    } else {
        indexer_topk_onepass<24><<<nrows, 512, 0, stream>>>(score, extra, dst, n_cells, nrows, n_blocks, k, r, reg.get());
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}
