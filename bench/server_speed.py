"""Prefill and decode speed of llama-server with the kernels switched off and on (tokens per second).

    python bench/server_speed.py --server build/bin/llama-server --model gemma-4-26B-A4B-IQ3_S.gguf [--json results/server_speed.json]

The variants run in turn, --rounds times; the table shows the median over the rounds.
Nothing else may use the GPU meanwhile.
"""
import argparse
import json
import statistics

from llama_server import Server, add_arguments, repository_text


def measure(server, sizes, long_size):
    tokens = server.tokenize(repository_text())
    need = max(2048 + 8, long_size)
    tokens = (tokens * (need // len(tokens) + 1))[:need]
    run = lambda n, answer, start=0: server.complete(tokens[start:start + n], answer, cache_prompt=False, ignore_eos=True)['timings']
    run(64, 8)
    result = {}
    for n in sizes:
        run(n, 1)
        result[f'prefill {n}'] = statistics.median(run(n, 1, i)['prompt_per_second'] for i in range(3))
    result['decode'] = statistics.median(run(300, 96, i)['predicted_per_second'] for i in range(2))
    last = run(long_size, 48)
    result[f'prefill {long_size}'] = last['prompt_per_second']
    result[f'decode after {long_size}'] = last['predicted_per_second']
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, ['base', 'moe', 'both', 'all'])
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--sizes', type=int, nargs='+', default=[100, 500, 2048])
    parser.add_argument('--long', type=int, default=12288)
    args = parser.parse_args()
    runs = {v: [] for v in args.variants}
    for _ in range(args.rounds):
        for variant in args.variants:
            with Server(args, variant) as server:
                runs[variant].append(measure(server, args.sizes, args.long))
            print(variant, json.dumps({k: round(v, 1) for k, v in runs[variant][-1].items()}), flush=True)
    names = list(runs[args.variants[0]][0])
    print('\n| tokens/s | ' + ' | '.join(args.variants) + ' |\n|---|' + '---:|' * len(args.variants))
    for name in names:
        print(f'| {name} | ' + ' | '.join(f'{statistics.median(r[name] for r in runs[v]):.1f}' for v in args.variants) + ' |')
    if args.json:
        args.json.write_text(json.dumps({v: [{k: round(x, 2) for k, x in r.items()} for r in rs] for v, rs in runs.items()}, indent=1) + '\n')


if __name__ == '__main__':
    main()
