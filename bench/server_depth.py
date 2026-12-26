"""Speed of llama-server deep in a long chat, kernels switched off and on (tokens per second).

    python bench/server_depth.py --server build/bin/llama-server --model Qwen4-35B-A3B-IQ3_S.gguf --preset qwen4 --draft --states FOLDER

Reading a long text takes minutes, so the text up to every depth is read once and the state is kept in FOLDER (about 1.1 GiB at 100000 tokens).
Then each variant starts from the same states: it reads --step tokens more and writes three answers of 128 tokens.  Three short
instructions lead to the answers; they are not questions about the text.
"""
import argparse
import json
import statistics
from pathlib import Path

from llama_server import Server, add_arguments, repository_text

ASK = ('Explain what this code does.', 'Write a short summary.', 'Write a small Python class with a test.')


def text_tokens(server, need, files):
    text = '\n'.join(p.read_text(encoding='utf8', errors='replace') for p in files) if files else repository_text()
    tokens = server.tokenize(text)
    if len(tokens) < need:
        raise SystemExit(f'the text has {len(tokens)} tokens, {need} are needed: name more files with --text')
    return tokens


def measure(server, tokens, depth, step):
    server.request('slots/0?action=restore', dict(filename=f'depth-{depth}.bin'))
    end = depth + step
    read = server.complete(tokens[:end], 1, cache_prompt=True)['timings']
    answers = []
    for i, question in enumerate(ASK):
        prompt = tokens[:end - 40 * i] + server.tokenize('\n\n' + question + '\n\n')
        answers.append(server.complete(prompt, 128, cache_prompt=True, ignore_eos=True)['timings']['predicted_per_second'])
    return dict(read=read['prompt_per_second'], read_tokens=read['prompt_n'], answers=answers)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(parser, ['base', 'all'])
    parser.add_argument('--states', type=Path, required=True)
    parser.add_argument('--depths', type=int, nargs='+', default=[8000, 30000, 60000, 90000])
    parser.add_argument('--step', type=int, default=4096)
    parser.add_argument('--text', type=Path, nargs='+', default=[], help='files that make up the text; default: the kernels of this repository')
    parser.add_argument('--rounds', type=int, default=1)
    args = parser.parse_args()
    args.states.mkdir(parents=True, exist_ok=True)
    extra = ('--slot-save-path', str(args.states))
    need = max(args.depths) + args.step
    missing = [d for d in sorted(args.depths) if not (args.states / f'depth-{d}.bin').exists()]
    if missing:
        with Server(args, args.variants[-1], extra) as server:
            tokens = text_tokens(server, need, args.text)
            for depth in missing:
                server.complete(tokens[:depth], 1, cache_prompt=True, timeout=1200)
                server.request('slots/0?action=save', dict(filename=f'depth-{depth}.bin'))
                print('state', depth, flush=True)
    report = {v: [] for v in args.variants}
    for _ in range(args.rounds):
        for variant in args.variants:
            with Server(args, variant, extra) as server:
                tokens = text_tokens(server, need, args.text)
                server.complete(tokens[:300], 2)
                report[variant].append({depth: measure(server, tokens, depth, args.step) for depth in args.depths})
            print(variant, json.dumps(report[variant][-1]), flush=True)
    value = {'read': lambda m: m['read'], 'answers': lambda m: statistics.mean(m['answers'])}
    print('\n| tokens/s | ' + ' | '.join(args.variants) + ' |\n|---|' + '---:|' * len(args.variants))
    for kind, name in (('read', f'reading {args.step} tokens after'), ('answers', 'answers after')):
        for depth in args.depths:
            print(f'| {name} {depth} | ' + ' | '.join(f'{statistics.median(value[kind](r[depth]) for r in report[v]):.1f}' for v in args.variants) + ' |')
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
