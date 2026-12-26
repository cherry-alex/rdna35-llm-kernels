"""Attention kernel for 1 to 4 new tokens on its own: relative error against fp64 attention and time per call.

    python bench/bench_attention_decode.py [--json results/attention_decode.json]

The shapes are those of the sliding-window layers of Gemma 4 26B A4B: 16 query heads, 8 KV heads of 256, a window of 1024 cells somewhere
in a ring.  "holes" hides a third of the cells inside the window and adds finite mask values.  The rotated output and the Q8_1 blocks are
checked too.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from bench_attention import q8_0_cache
from hiprun import F, I, Z, Module

HEADS, KV_HEADS, DIM = 16, 8, 256
CASES = [   # rows, cells, visible cells, first visible cell, kind of mask
    (1, 1792, 1024, 1500, 'window'), (1, 3072, 1024, 2600, 'window'), (1, 3072, 1024, 77, 'holes'), (1, 256, 200, 0, 'window'), (1, 256, 256, 0, 'none'),
    (2, 1792, 1024, 1500, 'window'), (3, 1792, 1024, 900, 'holes'), (4, 1792, 1024, 1500, 'window'), (4, 3072, 1024, 2600, 'window'), (4, 256, 100, 3, 'window'),
]
WRAPPER = '''
template <int R> __global__ __attribute__((amdgpu_flat_work_group_size(256, 256))) void decode(
    const unsigned char * Q, size_t qs, size_t qh, const unsigned char * K, size_t ks, size_t kh, const unsigned char * V, size_t vs, size_t vh,
    const unsigned char * mask, size_t ms, float * O, float * rotated, unsigned char * q8_1, int n_rows, int n_head, int n_blocks, float scale) {
    rdna35_fa_decode<R>(Q, qs, qh, K, ks, kh, V, vs, vh, mask, ms, O, rotated, q8_1, n_rows, n_head, n_blocks, scale);
}
'''


def make_mask(rows, cells, seen, first, kind):
    if kind == 'none':
        return None
    mask = torch.full((rows, cells), float('-inf'), device='cuda').half()
    for row in range(rows):
        cell = (torch.arange(seen, device='cuda') + first + row) % cells
        if kind == 'holes':
            keep = torch.rand(seen, device='cuda') > 1 / 3
            mask[row, cell] = torch.where(keep, -2 * torch.rand(seen, device='cuda'), float('-inf')).half()
        else:
            mask[row, cell] = 0
    return mask


def relative(got, want):
    return float((got.double() - want).norm() / want.norm())


def q8_1_differences(blocks, values):
    """Compares with the definition: d = max |x| / 127, round half away from zero, { fp16 d, fp16 d * sum, int8[32] }."""
    x = values.reshape(-1, 32)
    d = x.abs().amax(-1) / 127
    q = torch.sign(x) * torch.floor((x / d[:, None]).abs() + .5)
    head = blocks[:, :4].contiguous().view(torch.float16)
    return int((blocks[:, 4:].view(torch.int8) != q).sum() + (head[:, 0] != d.half()).sum() + (head[:, 1] != (d * q.sum(-1)).half()).sum())


def run(module, rows, cells, seen, first, kind, repeats):
    Q = torch.randn(HEADS, rows, DIM, device='cuda') * .08
    K, k_values = q8_0_cache(cells, KV_HEADS, DIM)
    V, v_values = q8_0_cache(cells, KV_HEADS, DIM)
    mask = make_mask(rows, cells, seen, first, kind)
    out = torch.full((rows, HEADS, DIM), float('nan'), device='cuda')
    rotated = torch.full_like(out, float('nan')) if rows == 1 else None
    blocks = torch.zeros(rows * HEADS * 8, 36, dtype=torch.uint8, device='cuda')
    per_group, block_row = 1 if rows == 1 else 2, DIM // 32 * 34
    pointer = lambda t: Z(0) if t is None else t

    def call():
        module.launch(f'decode<{per_group}>', (KV_HEADS, (rows + per_group - 1) // per_group), 256, Q, Z(DIM * 4), Z(rows * DIM * 4), K, Z(KV_HEADS * block_row),
                      Z(block_row), V, Z(KV_HEADS * block_row), Z(block_row), pointer(mask), Z(cells * 2), out, pointer(rotated), blocks,
                      I(rows), I(HEADS), I(cells // 32), F(1.))

    call()
    torch.cuda.synchronize()
    scores = torch.einsum('hqrd,nhd->rhqn', Q.double().reshape(KV_HEADS, 2, rows, DIM), k_values)
    if mask is not None:
        scores += mask.double()[:, None, None]
    want = torch.einsum('rhqn,nhd->rhqd', torch.softmax(scores, -1), v_values).reshape(rows, HEADS, DIM)
    error = relative(out, want)
    if rotated is not None:
        signs = [[(-1.) ** bin(i & j).count('1') / 8 for j in range(64)] for i in range(64)]
        turned = want.reshape(-1, 64) @ torch.tensor(signs, dtype=torch.float64, device='cuda')
        error = max(error, relative(rotated, turned.reshape(want.shape)))
    different = q8_1_differences(blocks, out if rotated is None else rotated)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(100):
            call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) / 100 * 1e6)
    return dict(rows=rows, cells=cells, visible=seen, mask=kind, us=round(statistics.median(times), 1), rel_error=float(f'{error:.2g}'), q8_1_differences=different)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--arch', default='gfx1150')
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.manual_seed(11)
    kernels = Path(__file__).resolve().parents[1] / 'kernels'
    source = ''.join((kernels / n).read_text(encoding='utf8') for n in ('fattn-rdna35-kernel.cuh', 'fattn-rdna35-decode-kernel.cuh')) + WRAPPER
    module = Module(source, ['decode<1>', 'decode<2>'], args.arch)
    report = dict(resources={r: module.resources(f'decode<{r}>') for r in (1, 2)}, cases=[])
    print(json.dumps(report['resources']))
    for case in CASES:
        report['cases'].append(run(module, *case, args.repeats))
        print(json.dumps(report['cases'][-1]), flush=True)
    worst, different = max(c['rel_error'] for c in report['cases']), sum(c['q8_1_differences'] for c in report['cases'])
    print('worst relative error', worst, 'different Q8_1 values', different)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')
    if not worst < 1e-5 or different:
        raise SystemExit('FAILED')


if __name__ == '__main__':
    main()
