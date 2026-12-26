"""Do the kernels change what the model predicts?  Probability of the true next token along one long text, switches off and on.

    python bench/server_quality.py --server build/bin/llama-server --model gemma-4-26B-A4B-IQ3_S.gguf [--json results/server_quality.json]

Exact equality is not expected: the order of fp32 additions differs.  Look at nll_change next to its standard error (negative = the
second variant predicts the text better), and compare with the noise floor, the stock kernels against themselves with another batch size:

    python bench/server_quality.py --server ... --model ... --variants base base --second-ubatch 512

The points are spread over the text, as much of it as fits into the context, so between two of them the model reads a longer batch.  --step 1 or --step 4 puts them that many tokens
apart instead: this is how the kernel for answers gets work.

    python bench/server_quality.py --server ... --model ... --variants both all --first 3000 --step 1

For Qwen4 add --preset qwen4.  Between "without-exact" and "all" nothing may change there: the report must say identical = points.
"""
import argparse
import json
import math
import statistics

from llama_server import PRESETS, Server, add_arguments, repository_text


def predictions(server, points, first, step, context):
    tokens = server.tokenize(repository_text())[:context - 8]
    step = step or (len(tokens) - 1 - first) // points
    result = []
    for i in range(points):
        at = first + i * step
        reply = server.complete(tokens[:at], 1, cache_prompt=True, n_probs=40)
        top = {t['id']: t['logprob'] for t in reply['completion_probabilities'][0]['top_logprobs']}
        result.append((tokens[at], top))
    return result


def compare(args, variants, sizes, first, second):
    pairs = [(a[true], b[true]) for (true, a), (_, b) in zip(first, second) if true in a and true in b]
    difference = [a - b for a, b in pairs]
    best = lambda top: max(top, key=top.get)
    return dict(variants=variants, ubatch=sizes, first=args.first, step=args.step, points=args.points, counted=len(pairs),
                mean_nll=[round(-statistics.mean(p[i] for p in pairs), 4) for i in (0, 1)],
                nll_change=round(statistics.mean(difference), 4), standard_error=round(statistics.stdev(difference) / math.sqrt(len(pairs)), 4),
                identical=sum(a == b for (_, a), (_, b) in zip(first, second)),
                same_first_choice=sum(best(a) == best(b) for (_, a), (_, b) in zip(first, second)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, ['base', 'all'])
    parser.add_argument('--points', type=int, default=150)
    parser.add_argument('--first', type=int, default=600)
    parser.add_argument('--step', type=int, help='tokens between two points; default: spread over the whole text')
    parser.add_argument('--second-ubatch', type=int, help='batch size for the last variant')
    args = parser.parse_args()
    if len(args.variants) < 2:
        parser.error('at least two variants are needed; every one is compared with the last')
    seen = []
    first_size = args.ubatch or PRESETS[args.preset]['ubatch']
    sizes = [first_size] * (len(args.variants) - 1) + [args.second_ubatch or first_size]
    for variant, args.ubatch in zip(args.variants, sizes):
        with Server(args, variant) as server:
            seen.append(predictions(server, args.points, args.first, args.step, args.context or PRESETS[args.preset]['context']))
    reports = [compare(args, [args.variants[i], args.variants[-1]], [sizes[i], sizes[-1]], seen[i], seen[-1]) for i in range(len(seen) - 1)]
    result = reports[0] if len(reports) == 1 else reports
    print(json.dumps(result, indent=1))
    if args.json:
        args.json.write_text(json.dumps(result, indent=1) + '\n')


if __name__ == '__main__':
    main()
