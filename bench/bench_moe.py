"""Routed-expert GEMM on its own: relative error against fp64 and time per call.

    python bench/bench_moe.py --ggml-common PATH/ggml/src/ggml-common.h [--type iq3_s iq4_nl] [--json results/moe.json]

The shapes are those of Gemma 4 26B A4B: 128 experts, 8 per token, 768 tokens.  ggml-common.h is only read for the IQ3_S grid.
Row distributions: "random" = popular and unpopular experts, "skewed" = stronger, "even" = the same number for every expert.
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

import torch

from hiprun import I, Z, Module

EXPERTS, TOKENS, PER_TOKEN = 128, 768, 8
SHAPES = dict(iq3_s=(1408, 2816), iq4_nl=(2816, 704))     # rows, columns of one expert
IQ4_NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
WIDTHS = (1, 2, 3)


def read_grid(path):
    text = path.read_text(encoding='utf8')
    table = text[text.index('iq3s_grid, 512'):].split('GGML_TABLE_END')[0]
    grid = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', table)]
    assert len(grid) == 512
    return grid


def random_weights(kind, rows, columns):
    size, step = (columns // 256 * 110, 110) if kind == 'iq3_s' else (columns // 32 * 18, 18)
    W = torch.randint(0, 256, (EXPERTS, rows, size), device='cuda', dtype=torch.uint8)
    scale = (torch.rand(EXPERTS, rows, size // step, device='cuda') * .004 + .001).half()
    W.view(EXPERTS, rows, -1, step)[..., :2] = scale.view(torch.uint8).view(EXPERTS, rows, -1, 2)
    return W


def dequantize(kind, w, grid):
    """One expert as fp64, straight from the format description."""
    rows, step = w.shape[0], 110 if kind == 'iq3_s' else 18
    w = w.view(rows, -1, step)
    scale = w[..., :2].contiguous().view(torch.float16).double()
    bit = torch.arange(8, device='cuda')
    if kind == 'iq4_nl':
        table = torch.tensor(IQ4_NL, device='cuda')
        q = w[..., 2:].long()
        return (torch.cat((table[q & 15], table[q >> 4]), -1) * scale).view(rows, -1)
    grid = torch.tensor(grid, device='cuda')
    values = torch.stack([(grid >> (8 * i)) & 255 for i in range(4)], -1)
    low, high, sign, scales = w[..., 2:66].long(), w[..., 66:74].long(), w[..., 74:106].long(), w[..., 106:110].long()
    high = ((high[..., None] >> bit) & 1).flatten(-2)
    sign = ((sign[..., None] >> bit) & 1).flatten(-2)
    v = values[low + 256 * high].flatten(-2)
    v = torch.where(sign > 0, -v, v)
    scales = (torch.stack((scales & 15, scales >> 4), -1).flatten(-2) * 2 + 1).repeat_interleave(32, -1)
    return (v * scales * scale).view(rows, -1)


def routing(kind):
    """Rows sorted by expert: source row, destination row, bounds of every expert."""
    if kind == 'even':
        ids = torch.stack([(torch.arange(PER_TOKEN) * (EXPERTS // PER_TOKEN) + t % (EXPERTS // PER_TOKEN)) % EXPERTS for t in range(TOKENS)])
    else:
        ids = (torch.randn(EXPERTS) * (.8 if kind == 'random' else 1.6) + torch.randn(TOKENS, EXPERTS)).topk(PER_TOKEN, -1).indices
    source = torch.arange(TOKENS)[:, None].expand_as(ids).reshape(-1)
    order = ids.reshape(-1).argsort(stable=True)
    count = torch.bincount(ids.reshape(-1), minlength=EXPERTS)
    bounds = torch.cat((torch.zeros(1, dtype=torch.long), count.cumsum(0)))
    return source[order].int().cuda(), order.int().cuda(), bounds.int().cuda(), count.tolist()


def tile_room(width, rows):    # moe_pack_cap / moe_pack_off
    return {1: EXPERTS, 2: 2 * EXPERTS, 3: rows // 48 + EXPERTS // 3 + 1}[width], {1: 0, 2: EXPERTS, 3: 3 * EXPERTS}[width]


def run(module, kind, grid, repeats):
    rows, columns = SHAPES[kind]
    W, X = random_weights(kind, rows, columns), torch.randn(TOKENS, columns, device='cuda')
    packed = torch.zeros(TOKENS, columns // 64 * 72, dtype=torch.uint8, device='cuda')
    iq3 = 'true' if kind == 'iq3_s' else 'false'
    results = []
    for name in ('random', 'skewed', 'even'):
        source, target, bounds, count = routing(name)
        total = len(source)
        out = torch.zeros(total, rows, device='cuda')
        tiles = torch.zeros(3 * EXPERTS + tile_room(3, total)[0], dtype=torch.int32, device='cuda')

        def call():
            module.launch('moe_pack_quant_kernel', (columns // 64, (TOKENS + 15) // 16), 256, X, packed, I(TOKENS), I(columns))
            module.launch('moe_pack_desc_kernel', (1, 1), 1024, bounds, tiles, I(EXPERTS), I(total))
            for width in reversed(WIDTHS):
                room, offset = tile_room(width, total)
                module.launch(f'moe_pack_gemm_kernel<{iq3}, {width}>', ((rows + 31) // 32, room), 32, W, Z(W[0].numel()), packed,
                              source, target, bounds, tiles[offset:], out, I(rows), I(columns))

        call()
        torch.cuda.synchronize()
        # activations exactly as the kernel quantized them, then everything in fp64
        groups = packed.view(TOKENS, -1, 72)
        x_scale = groups[..., 64:].contiguous().view(torch.float32).double().repeat_interleave(32, -1)
        x = (groups[..., :64].contiguous().view(torch.int8).double() * x_scale).view(TOKENS, columns)
        rounding = float(((x - X.double()).abs() / x_scale.view(TOKENS, columns)).max())
        first = bounds.tolist()
        errors = []
        for expert in [e for e in range(EXPERTS) if count[e]]:
            rows_of = slice(first[expert], first[expert + 1])
            want = x[source[rows_of].long()] @ dequantize(kind, W[expert], grid).T
            errors.append(float((out[target[rows_of].long()].double() - want).norm() / want.norm()))
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            for _ in range(4):
                call()
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) / 4 * 1000)
        results.append(dict(type=kind, routing=name, rows_per_expert=[min(count), max(count)], ms=round(statistics.median(times), 3),
                            rel_error=float(f'{max(errors):.2g}'), quant_error_steps=round(rounding, 3)))
        print(json.dumps(results[-1]), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ggml-common', type=Path, required=True)
    parser.add_argument('--type', nargs='+', default=list(SHAPES), choices=list(SHAPES))
    parser.add_argument('--arch', default='gfx1150')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.manual_seed(7)
    grid = read_grid(args.ggml_common)
    here = Path(__file__).resolve().parent
    source = '\n'.join([
        (here / 'ggml_shim.h').read_text(encoding='utf8'),
        '__device__ const uint32_t iq3s_grid[512] = {' + ','.join(f'{g:#x}u' for g in grid) + '};',
        (here.parent / 'kernels/moe-pack-kernel.cuh').read_text(encoding='utf8')])
    gemm = [f"moe_pack_gemm_kernel<{'true' if k == 'iq3_s' else 'false'}, {w}>" for k in args.type for w in WIDTHS]
    module = Module(source, ['moe_pack_quant_kernel', 'moe_pack_desc_kernel', *gemm], args.arch)
    report = dict(resources={n: module.resources(n) for n in gemm}, cases=[])
    print(json.dumps(report['resources']))
    for kind in args.type:
        report['cases'] += run(module, kind, grid, args.repeats)
    worst = max(c['rel_error'] for c in report['cases'])
    print('worst relative error', worst)
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')
    if not worst < 1e-5:
        raise SystemExit('FAILED: the error is larger than fp32 accumulation explains')


if __name__ == '__main__':
    main()
