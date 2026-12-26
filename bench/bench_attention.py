"""Flash attention kernel on its own: relative error against fp64 attention and time per call.

    python bench/bench_attention.py [--dim 256 512] [--json results/attention.json]

The shapes are those of Gemma 4 26B A4B: 16 query heads, 8 KV heads of 256 (sliding window of 1024) or 2 KV heads of 512.
"swa" = sliding window, "causal" = everything before the row, "ring" = sliding window over a cache that has wrapped around and
has a hole of empty cells.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from hiprun import F, I, Z, Module

EMPTY = -2**31
WINDOW = 1024
CASES = {
    256: [(764, 768, 'swa'), (764, 1792, 'swa'), (764, 1792, 'ring'), (296, 512, 'swa'), (97, 256, 'swa'), (40, 1792, 'ring'), (20, 1792, 'ring')],
    512: [(764, 768, 'causal'), (764, 6144, 'causal'), (764, 6144, 'ring'), (296, 512, 'causal'), (97, 4096, 'causal'), (20, 6144, 'ring')],
}
WRAPPERS = '''
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void mask(
    const int * pos, const int * lo, const int * hi, unsigned * bits, unsigned * state, int n_rows, int n_blocks) {
    rdna35_fa_mask(pos, lo, hi, bits, state, n_rows, n_blocks);
}
template <int D> __global__ __attribute__((amdgpu_flat_work_group_size(D, D))) void attention(
    const unsigned char * Q, size_t qs, size_t qh, const unsigned char * K, size_t ks, size_t kh, const unsigned char * V, size_t vs, size_t vh,
    const unsigned * bits, const unsigned * state, float * O, int n_rows, int n_blocks, int n_head, int heads_per_kv, float scale) {
    rdna35_fa<D>(Q, qs, qh, K, ks, kh, V, vs, vh, bits, state, O, n_rows, n_blocks, n_head, heads_per_kv, scale);
}
'''


def q8_0_cache(cells, heads, dim):
    """Random q8_0 rows: 2 bytes of fp16 scale + 32 int8.  Returns the bytes and the fp64 values."""
    blocks = torch.randint(-127, 128, (cells, heads, dim // 32, 34), device='cuda', dtype=torch.int8)
    scale = (torch.rand(cells, heads, dim // 32, 1, device='cuda') * .01 + .005).half()
    blocks[..., :2] = scale.view(torch.int8)
    return blocks, (blocks[..., 2:].double() * scale.double()).reshape(cells, heads, dim)


def positions(rows, cells, kind):
    first = cells - (rows + 31) // 32 * 32
    row = torch.arange(rows, device='cuda') + first
    pos = torch.arange(cells, device='cuda')
    if kind == 'ring':
        pos = pos.roll(cells // 3 + 5)
        pos[cells // 2:cells // 2 + 40] = EMPTY
    lo = torch.zeros_like(row) if kind == 'causal' else row - WINDOW + 1
    visible = (pos[None] >= lo[:, None].clamp(min=0)) & (pos[None] <= row[:, None])
    return pos.int(), lo.int(), row.int(), visible


def run(module, dim, rows, cells, kind, repeats):
    heads, kv_heads = 16, 8 if dim == 256 else 2
    Q = torch.randn(rows, heads, dim, device='cuda') * (.08 if dim == 256 else .055)
    K, k_values = q8_0_cache(cells, kv_heads, dim)
    V, v_values = q8_0_cache(cells, kv_heads, dim)
    pos, lo, hi, visible = positions(rows, cells, kind)
    blocks, tiles = cells // 32, (rows + 63) // 64
    chunks = (blocks + 31) // 32
    bits = torch.zeros(tiles * 64 * blocks, dtype=torch.int32, device='cuda')
    state = torch.zeros(tiles * chunks * 2, dtype=torch.int32, device='cuda')
    out = torch.zeros(rows, heads, dim, device='cuda')
    block_row = dim // 32 * 34

    def call():
        module.launch('mask', (chunks, tiles), 256, pos, lo, hi, bits, state, I(rows), I(blocks))
        module.launch(f'attention<{dim}>', (tiles * heads // 2, 1), dim, Q, Z(heads * dim * 4), Z(dim * 4), K, Z(kv_heads * block_row), Z(block_row),
                      V, Z(kv_heads * block_row), Z(block_row), bits, state, out, I(rows), I(blocks), I(heads), I(heads // kv_heads), F(1.))

    call()
    torch.cuda.synchronize()
    errors = []
    for head in range(heads):
        kv = head * kv_heads // heads
        scores = (Q[:, head].double() @ k_values[:, kv].T).masked_fill(~visible, float('-inf'))
        want = torch.softmax(scores, -1) @ v_values[:, kv]
        errors.append(float((out[:, head].double() - want).norm() / want.norm()))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(4):
            call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / 4 * 1000)
    return dict(dim=dim, rows=rows, cells=cells, mask=kind, ms=round(statistics.median(times), 3), rel_error=float(f'{max(errors):.2g}'))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dim', type=int, nargs='+', default=[256, 512], choices=[256, 512])
    parser.add_argument('--arch', default='gfx1150')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.manual_seed(11)
    source = (Path(__file__).resolve().parents[1] / 'kernels/fattn-rdna35-kernel.cuh').read_text(encoding='utf8') + WRAPPERS
    module = Module(source, ['mask', *[f'attention<{d}>' for d in args.dim]], args.arch)
    report = dict(resources={d: module.resources(f'attention<{d}>') for d in args.dim}, cases=[])
    print(json.dumps(report['resources']))
    for dim in args.dim:
        for case in CASES[dim]:
            report['cases'].append(run(module, dim, *case, args.repeats))
            print(json.dumps(report['cases'][-1]), flush=True)
    worst = max(c['rel_error'] for c in report['cases'])
    print('worst relative error', worst)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')
    if not worst < 1e-3:
        raise SystemExit('FAILED: the error is larger than fp16 products explain')


if __name__ == '__main__':
    main()
