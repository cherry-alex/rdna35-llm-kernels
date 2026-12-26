"""The three kernels written for Qwen4 on their own, on the real weights of a model file: relative error against fp64.

    python bench/bench_qwen4.py --model FILE.gguf [MORE.gguf] --ggml-common PATH/ggml/src/ggml-common.h --ggml-base PATH/ggml-base.dll
        [--json results/qwen4_kernels.json]

--model takes every file the model is split into.  ggml-common.h is read for the tables of the IQ formats, and the ggml-base library of
a llama.cpp build unpacks the weights for the reference.

pair    gate, up and SwiGLU of the experts for a prompt batch
step    one hyper-connection step for a prompt batch: update of the 4 streams, norm, injection weights, mixed input of the next block
few     the whole expert layer for 2 to 8 tokens.  Between its two launches the values are rounded to Q8.  A value that lies exactly between two
        steps may go either way; such ties are counted, and the second launch is compared with what the first one really wrote.
"""
import argparse
import json
from pathlib import Path

import torch

from gguf_weights import Dequantizer, Weights, grids
from hiprun import F, I, Z, Module

EXPERTS, PER_TOKEN, WIDTH, HIDDEN, STREAMS, LOW = 256, 8, 2048, 512, 4, 256
PAIR_FORMATS = ('iq3_s', 'iq3_xxs', 'iq2_s', 'iq2_xs', 'iq2_xxs', 'iq1_m')   # template argument = position
FEW_FORMATS = ('iq3_s', 'iq3_xxs')
PAIR_ERROR, STEP_ERROR, FEW_ERROR = 5e-3, 1e-2, 1e-6                          # fp16 products, fp16 streams, integers and fp32
silu = torch.nn.functional.silu


def random_input(tokens, *shape):
    """Rows of different size with two large outliers, as in real activations."""
    x = torch.randn(tokens, *shape, device='cuda') * torch.exp(torch.randn(tokens, *[1] * len(shape), device='cuda') * 2)
    x[..., 77] *= 60
    x[..., 1500] *= -250
    return x


def row_errors(got, want):
    return (got.double() - want).norm(dim=-1) / want.norm(dim=-1)


def summary(errors):
    return dict(mean=float(f'{float(errors.mean()):.2g}'), worst=float(f'{float(errors.max()):.2g}'))


def q8_block(x):
    """Rows as Q8_0 with a scale per 32 values: the bytes the kernel for answers reads, and their exact values."""
    v = x.view(-1, 32)
    scale = v.abs().amax(-1, keepdim=True) / 127
    q, half = torch.round(v / scale), scale.half()
    raw = torch.zeros(len(v), 36, dtype=torch.uint8, device='cuda')
    raw[:, :2] = half.view(-1, 1).contiguous().view(torch.uint8).view(-1, 2)
    raw[:, 4:] = q.to(torch.int8).view(torch.uint8)
    return raw.view(-1).contiguous(), (q.double() * half.double()).view_as(x)


def same_rounding(written, exact):
    """The Q8 rows the kernel wrote, as fp64, and the number of ties (values and row scales) it rounded the other way.  Any other
    difference is an error."""
    raw, _ = q8_block(exact.float())
    mine, reference = written.view(-1, 36), raw.view(-1, 36)
    values = lambda b: b[:, 4:].contiguous().view(torch.int8).double()
    scale = lambda b: b[:, :2].contiguous().view(torch.float16).double()
    different = values(mine) != values(reference)
    steps = exact.view(-1, 32) / (exact.view(-1, 32).abs().amax(-1, keepdim=True) / 127)
    tie = ((steps - steps.floor() - .5).abs() < 1e-4) & ((values(mine) - steps).abs() < .501)
    largest, ours, theirs = exact.view(-1, 32).abs().amax(-1) / 127, scale(mine).view(-1), scale(reference).view(-1)
    scale_tie = (((ours + theirs) / 2 - largest).abs() < 1e-6 * largest) & ((ours - theirs).abs() < 2e-3 * largest)   # halfway in fp16
    if not bool((tie | ~different).all()) or not bool((scale_tie | (ours == theirs)).all()):
        raise SystemExit('FAILED: the values between the two launches differ by more than a tie')
    return (values(mine) * scale(mine)).view(-1), int(different.sum()) + int((ours != theirs).sum())


def expert_layers(weights, formats, names):
    """Layers by format, at most two of each."""
    found = {}
    for layer in range(200):
        kinds = tuple(weights.kind(f'blk.{layer}.ffn_{n}_exps.weight') for n in names)
        if kinds[0] == kinds[1] and all(k in formats for k in kinds):
            found.setdefault(kinds, []).append(layer)
    return [(kinds, layer) for kinds, layers in found.items() for layer in layers[:2]]


def check_pair(module, weights, unpack, tokens):
    results = []
    for (kind, _), layer in expert_layers(weights, PAIR_FORMATS, ('gate', 'up')):
        x = random_input(tokens, WIDTH)
        ids = (torch.randn(EXPERTS) * .8 + torch.randn(tokens, EXPERTS)).topk(PER_TOKEN, -1).indices
        order = ids.reshape(-1).argsort(stable=True)
        source = torch.arange(tokens)[:, None].expand_as(ids).reshape(-1)[order].int().cuda()
        target, count = order.int().cuda(), torch.bincount(ids.reshape(-1), minlength=EXPERTS)
        bounds = torch.cat((torch.zeros(1, dtype=torch.long), count.cumsum(0))).int()
        rows, first, on_gpu = len(source), bounds.tolist(), bounds.cuda()
        gate, up = (weights.raw(f'blk.{layer}.ffn_{n}_exps.weight') for n in ('gate', 'up'))
        size = len(gate) // EXPERTS
        room = lambda width: EXPERTS if width < 4 else rows // 64 + EXPERTS // 4 + 1   # moe_pair_cap
        packed = torch.zeros(tokens, WIDTH * 2 + 128, dtype=torch.uint8, device='cuda')
        tiles = torch.zeros(3 * EXPERTS + room(4), dtype=torch.int32, device='cuda')
        out = torch.zeros(rows, HIDDEN, device='cuda')
        module.launch('moe_pair_act_kernel', (tokens, 1), 256, x, packed, I(tokens), I(WIDTH))
        module.launch('moe_pair_desc_kernel', (1, 1), 1024, on_gpu, tiles, I(EXPERTS), I(rows))
        for width in (4, 3, 2, 1):
            module.launch(f'moe_pair_gemm_kernel<{PAIR_FORMATS.index(kind)}, {width}>', ((HIDDEN + 63) // 64, room(width)), 128, gate, up,
                          Z(size), packed, source, target, on_gpu, tiles[(width - 1) * EXPERTS:], out, I(HIDDEN), I(WIDTH))
        errors = []
        for expert in [e for e in range(0, EXPERTS, 3) if count[e]]:
            g, u = (unpack(kind, w[expert * size:(expert + 1) * size], HIDDEN, WIDTH) for w in (gate, up))
            mine = slice(first[expert], first[expert + 1])
            values = x[source[mine].long()].double()
            errors.append(row_errors(out[target[mine].long()], silu(values @ g.T) * (values @ u.T)))
        results.append(dict(kernel='pair', layer=layer, type=kind, tokens=tokens, error=summary(torch.cat(errors))))
    return results


def check_step(module, weights, tokens):
    results = []

    def unpack8(raw, rows, columns):
        blocks = raw.view(rows, columns // 32, 34)
        scale = blocks[:, :, :2].contiguous().view(torch.float16).double()
        return (blocks[:, :, 2:].contiguous().view(torch.int8).double() * scale).view(rows, columns)

    for layer, part in ((3, 'ffn'), (12, 'attn'), (33, 'ffn')):
        down, up, gamma = (weights.raw(f'blk.{layer}.hc_{part}_{n}.weight') for n in ('down_inject', 'up', 'norm'))
        gamma = gamma.view(torch.float32)
        streams = torch.randn(tokens, STREAMS, WIDTH, device='cuda') * 3 * torch.exp(torch.randn(tokens, 1, 1, device='cuda'))
        streams[:, :, 99] *= 40
        block, inject = torch.randn(tokens, WIDTH, device='cuda'), torch.randn(tokens, STREAMS, device='cuda')
        updated, mixed = torch.zeros_like(streams), torch.zeros(tokens, WIDTH, device='cuda')
        mixed16 = torch.zeros(tokens, WIDTH, dtype=torch.bfloat16, device='cuda')
        normed = torch.zeros(tokens, WIDTH * STREAMS * 2 + 128, dtype=torch.uint8, device='cuda')
        low, next_inject = torch.zeros(tokens, LOW * 2 + 16, dtype=torch.uint8, device='cuda'), torch.zeros(tokens, STREAMS, device='cuda')
        groups, together = (tokens + 63) // 64, 8
        module.launch('hc_cn_kernel<16>', (tokens, 1), 128, inject, streams, block, gamma, updated, normed, F(2.), F(0.), F(1e-6))
        module.launch('hc_down_kernel', (groups, 1), 128, down, normed, low, next_inject, I(STREAMS), I(WIDTH), I(tokens), F(.25))
        module.launch('hc_gate_kernel', ((groups + together - 1) // together * together * (WIDTH // 64), 1), 128, up, low, normed, mixed, mixed16,
                      I(WIDTH), I(tokens), F(.25), I(together))
        some = slice(0, tokens, 7)
        new = streams[some].double() + block[some].double()[:, None] * (2 * torch.sigmoid(inject[some].double()))[:, :, None]
        x = (new * torch.rsqrt((new * new).mean(-1, keepdim=True) + 1e-6)).view(-1, STREAMS * WIDTH) * gamma.double()
        product = x @ unpack8(down, LOW + STREAMS, STREAMS * WIDTH).T * .25
        gate = torch.sigmoid(silu(product[:, :LOW]) @ unpack8(up, STREAMS * WIDTH, LOW).T)
        want = (gate * x).view(-1, STREAMS, WIDTH).mean(1)
        assert bool((mixed16 == mixed.to(torch.bfloat16)).all())
        results.append(dict(kernel='step', layer=layer, type=part, tokens=tokens, error=summary(row_errors(mixed[some], want)),
                            streams_error=summary(row_errors(updated[some].view(-1, STREAMS * WIDTH), new.view(-1, STREAMS * WIDTH))),
                            injection_error=summary(row_errors(next_inject[some], product[:, LOW:]))))
    return results


def check_few(module, weights, unpack):
    results = []
    for (kind, _, down_kind), layer in expert_layers(weights, FEW_FORMATS, ('gate', 'up', 'down')):
        gate, up, down = (weights.raw(f'blk.{layer}.ffn_{n}_exps.weight') for n in ('gate', 'up', 'down'))
        expert = lambda w, k, e, rows, columns: unpack(k, w[len(w) // EXPERTS * e:len(w) // EXPERTS * (e + 1)], rows, columns)
        for tokens in range(2, 9):
            halves = 2 if tokens > 4 else 1                               # 32 picks each
            raw, x = q8_block(torch.randn(tokens, WIDTH, device='cuda'))
            popular = torch.randperm(EXPERTS)[:12]                        # few enough that tokens share experts
            ids = torch.stack([popular[torch.randperm(12)[:PER_TOKEN]] for _ in range(tokens)]).int().cuda()
            share = torch.softmax(torch.randn(tokens, PER_TOKEN, device='cuda'), -1).contiguous()
            hidden = torch.zeros(halves * (32 * 576 + 256), dtype=torch.uint8, device='cuda')
            out = torch.zeros(tokens, WIDTH, device='cuda')
            module.launch(f'moe_few_gate_up_kernel<{FEW_FORMATS.index(kind)}, {halves}>', (16, 8 * tokens), 128, gate, up, raw, ids, share, hidden,
                          I(tokens), I(PER_TOKEN), I(WIDTH // 32 * 36))
            module.launch(f'moe_few_down_kernel<{FEW_FORMATS.index(down_kind)}, {tokens}>', (64, 1), 128, down, hidden, out)
            want, ties = torch.zeros(tokens, WIDTH, device='cuda', dtype=torch.double), 0
            for t in range(tokens):
                for slot, e in enumerate(ids[t].tolist()):
                    h = silu(expert(gate, kind, e, HIDDEN, WIDTH) @ x[t]) * (expert(up, kind, e, HIDDEN, WIDTH) @ x[t])
                    place = (t * PER_TOKEN + slot) * 576
                    h8, other = same_rounding(hidden[place:place + 576], h)
                    ties += other
                    want[t] += expert(down, down_kind, e, WIDTH, HIDDEN) @ h8 * float(share[t, slot])
            results.append(dict(kernel='few', layer=layer, type=f'{kind}, {down_kind}', tokens=tokens, ties=ties, error=summary(row_errors(out, want))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, nargs='+', required=True)
    parser.add_argument('--ggml-common', type=Path, required=True)
    parser.add_argument('--ggml-base', type=Path, required=True)
    parser.add_argument('--arch', default='gfx1150')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.manual_seed(3)
    here = Path(__file__).resolve().parent
    kernel = lambda name: (here.parent / 'kernels' / f'{name}-kernel.cuh').read_text(encoding='utf8')
    common = 'typedef unsigned long long uint64_t;\n' + (here / 'ggml_shim.h').read_text(encoding='utf8') + '\n' + grids(args.ggml_common) + '\n'
    pair = [f'moe_pair_gemm_kernel<{f}, {w}>' for f in range(len(PAIR_FORMATS)) for w in (1, 2, 3, 4)]
    few = [f'moe_few_gate_up_kernel<{f}, {h}>' for f in (0, 1) for h in (1, 2)] + [f'moe_few_down_kernel<{f}, {t}>' for f in (0, 1) for t in range(2, 9)]
    step = ['hc_cn_kernel<16>', 'hc_down_kernel', 'hc_gate_kernel']
    reading = Module(common + kernel('moe-pack') + kernel('moe-pair') + kernel('hc-read'),
                     ['moe_pair_act_kernel', 'moe_pair_desc_kernel', *pair, *step], args.arch)
    answers = Module(common + kernel('moe-few'), few, args.arch, options=('-w',))
    weights, unpack = Weights(args.model), Dequantizer(args.ggml_base)
    resources = {n: m.resources(n) for m, names in ((reading, pair[:4] + step), (answers, few)) for n in names}
    cases = check_pair(reading, weights, unpack, 33) + check_pair(reading, weights, unpack, 515)
    cases += check_step(reading, weights, 257) + check_few(answers, weights, unpack)
    limits, failed = dict(pair=PAIR_ERROR, step=STEP_ERROR, few=FEW_ERROR), []
    for case in cases:
        print(json.dumps(case))
        if not case['error']['worst'] < limits[case['kernel']]:
            failed.append(case)
    for name in limits:
        print(name, 'worst relative error of a row', max(c['error']['worst'] for c in cases if c['kernel'] == name))
    if args.json:
        args.json.write_text(json.dumps(dict(resources=resources, cases=cases), indent=1) + '\n')
    if failed:
        raise SystemExit(f'FAILED: {len(failed)} cases above the limit')


if __name__ == '__main__':
    main()
