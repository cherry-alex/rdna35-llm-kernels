"""Speculative decoding: answer speed by kind of text, without a drafter and with different settings (tokens per second).

    python bench/server_speculation.py --server build/bin/llama-server --model gemma-4-26B-A4B-IQ3_S.gguf --drafter mtp.gguf [--json out.json]

Greedy sampling, one answer of up to --tokens tokens per prompt.  "accepted" is the share of drafted tokens that the model kept.
Nothing else may use the GPU meanwhile.
"""
import argparse
import json
import statistics

from llama_server import Server, add_arguments, repository_text

SETUPS = {   # name: (types, most tokens per draft, least probability of a drafted token)
    'off': None,
    'mtp-2': ('draft-mtp', 2, .7),
    'mtp-3': ('draft-mtp', 3, .7),
    'mtp-3-any': ('draft-mtp', 3, 0),
    'mtp-5': ('draft-mtp', 5, .7),
    'ngram': ('ngram-mod', None, None),
    'mtp-3+ngram': ('draft-mtp,ngram-mod', 3, .7),
}
CODE = '''def load(path):
    rows = []
    for line in open(path):
        parts = line.strip().split(";")
        if len(parts) != 4:
            continue
        rows.append({"id": int(parts[0]), "name": parts[1], "price": float(parts[2]), "stock": int(parts[3])})
    return rows


def total(rows):
    value = 0
    for row in rows:
        value += row["price"] * row["stock"]
    return value


def cheapest(rows, count):
    ordered = sorted(rows, key=lambda row: row["price"])
    return [row["name"] for row in ordered[:count]]
'''
FACTS = ('Order 118: Hanna bought 3 lamps for 24.50 each on 4 May. Order 119: Viktor bought 1 desk for 310.00 on 6 May. Order 120: Mei bought '
         '12 candles for 2.10 each on 6 May. Order 121: Omar bought 2 chairs for 85.00 each on 9 May. Order 122: Lucia bought 5 frames for 11.90 each on 11 May.')


def prompts():
    return {
        'story': 'Write a short story about a lighthouse keeper who finds a letter in a bottle. No title.',
        'explanation': 'Explain to a curious teenager how a heat pump can heat a house in winter. Plain paragraphs.',
        'JSON': 'Return a JSON array with one object per order, keys order, customer, item, quantity, unit_price, date. JSON only.\n\n' + FACTS,
        'code edit': 'Add type hints and one-line docstrings to this file. Return the complete file only.\n\n' + CODE,
        'long context': repository_text()[:16000] + '\n\nDescribe in plain paragraphs what this code does and how its parts work together.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, ['all'])
    parser.add_argument('--drafter', help='GGUF file with the MTP drafter')
    parser.add_argument('--setups', nargs='+', default=list(SETUPS), choices=list(SETUPS))
    parser.add_argument('--tokens', type=int, default=200)
    parser.add_argument('--rounds', type=int, default=2)
    args = parser.parse_args()
    kinds = prompts()
    runs = {s: [] for s in args.setups}
    for _ in range(args.rounds):
        for setup in args.setups:
            extra = ['--jinja', '--reasoning', 'off']
            if SETUPS[setup]:
                types, most, least = SETUPS[setup]
                extra += ['--spec-type', types]
                if most:
                    if not args.drafter:
                        parser.error('--drafter is needed for ' + setup)
                    extra += ['--model-draft', args.drafter, '-ngld', '99', '--spec-draft-n-max', str(most), '--spec-draft-p-min', str(least)]
            result = {}
            with Server(args, args.variants[0], extra) as server:
                for kind, text in [('warm-up', 'Say hello.'), *kinds.items()]:
                    t = server.request('v1/chat/completions', dict(messages=[dict(role='user', content=text)], max_tokens=args.tokens,
                                                                   temperature=0, cache_prompt=False))['timings']
                    drafted = t.get('draft_n', 0)
                    result[kind] = dict(speed=round(t['predicted_per_second'], 2), tokens=t['predicted_n'], drafted=drafted,
                                        accepted=round(t.get('draft_n_accepted', 0) / drafted, 3) if drafted else None)
            del result['warm-up']
            runs[setup].append(result)
            print(setup, json.dumps(result), flush=True)
    print('\n| tokens/s | ' + ' | '.join(args.setups) + ' |\n|---|' + '---:|' * len(args.setups))
    for kind in kinds:
        print(f'| {kind} | ' + ' | '.join(f'{statistics.mean(r[kind]["speed"] for r in runs[s]):.1f}' for s in args.setups) + ' |')
    if args.json:
        args.json.write_text(json.dumps(runs, indent=1) + '\n')


if __name__ == '__main__':
    main()
