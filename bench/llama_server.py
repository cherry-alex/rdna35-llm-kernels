"""Start llama-server with a set of environment switches and talk to it (standard library only)."""
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

PORT = 52690


# environment variable -> its value when the kernel is on; 0 = off
MOE = {'GGML_CUDA_MOE_PACK': 1}
ATTENTION = {'GGML_CUDA_FA_RDNA35': 1}
ATTENTION_ANSWERS = {'GGML_CUDA_FA_RDNA35_DECODE': 1}
QWEN4_ROUNDING = {'GGML_CUDA_MOE_PAIR': 1, 'GGML_CUDA_MOE_FEW': 1, 'GGML_CUDA_HC_READ': 128}   # other rounding than the stock kernels
QWEN4_EXACT = {'GGML_CUDA_PLE_CONV_TILE': 1, 'GGML_CUDA_QSA3_Q4': 1, 'GGML_QSA_TOPK_ONEPASS': 1, 'GGML_CUDA_QSA_SCORE_BUTTERFLY': 1,
               'LLAMA_QSA_CLOSED_FORM': 1, 'LLAMA_ROWS_RELEASE_MIB': 256}                      # meant to give the same bits
EVERYTHING = {**MOE, **ATTENTION, **ATTENTION_ANSWERS, **QWEN4_ROUNDING, **QWEN4_EXACT}


def _on(*groups):
    active = {name for group in groups for name in group}
    return {name: str(value if name in active else 0) for name, value in EVERYTHING.items()}


VARIANTS = {   # the same binary; the switches are read once at start
    'base': _on(),
    'moe': _on(MOE),
    'attention': _on(ATTENTION),
    'both': _on(MOE, ATTENTION),   # the two kernels for reading of Gemma 4
    'without-exact': _on(MOE, ATTENTION, ATTENTION_ANSWERS, QWEN4_ROUNDING),
    'all': _on(EVERYTHING),
}

PRESETS = {   # server options and settings of the fork that both variants get
    'gemma4': dict(cache='q8_0', ubatch=768, context=32768, options=[], env={}),
    'qwen4': dict(
        cache='q4_0', ubatch=2048, context=131072,
        options=['--fit', 'off', '-ot', 'per_layer_token_embd=CPU', '--load-mode', 'mmap', '--lazy-mode', 'on',
                 '--ctx-checkpoints', '8', '--checkpoint-min-step', '4096'],
        env={'LLAMA_QSA_DENSE_DECODE_UNTIL': '4096', 'LLAMA_QSA_PREFILL_POOL': '1', 'LLAMA_MTP_VOCAB_BALANCED': '0',
             'LLAMA_MTP_SPARSE_DECODE': '1', 'LLAMA_MTP_SPARSE_DECODE_UNTIL': '32768'}),
}
QWEN4_DRAFT = ['--spec-type', 'draft-mtp', '--spec-draft-n-max', '3', '--spec-draft-p-min', '0.5', '--spec-draft-n-ubatch', '2048',
               '--spec-draft-mtp-vocab', '65536', '--cache-type-k-draft', 'q4_0', '--cache-type-v-draft', 'q4_0']


def add_arguments(parser, default_variants):
    parser.add_argument('--server', type=Path, required=True, help='llama-server built with the patch')
    parser.add_argument('--model', type=Path, required=True, help='GGUF file')
    parser.add_argument('--variants', nargs='+', default=default_variants, choices=list(VARIANTS))
    parser.add_argument('--preset', default='gemma4', choices=list(PRESETS))
    parser.add_argument('--context', type=int, help='default: from the preset')
    parser.add_argument('--ubatch', type=int, help='default: from the preset')
    parser.add_argument('--draft', action='store_true', help='speculative decoding with the MTP layer of Qwen4')
    parser.add_argument('--json', type=Path)


class Server:
    def __init__(self, args, variant, extra=()):
        preset = PRESETS[args.preset]
        ubatch = str(args.ubatch or preset['ubatch'])
        self.command = [str(args.server), '-m', str(args.model), '-ngl', '99', '-fa', 'on', '-ctk', preset['cache'], '-ctv', preset['cache'], '-np', '1',
                        '-c', str(args.context or preset['context']), '-b', ubatch, '-ub', ubatch, '--cache-ram', '0',
                        '--host', '127.0.0.1', '--port', str(PORT), *preset['options'], *(QWEN4_DRAFT if args.draft else []), *extra]
        folder = str(args.server.resolve().parent)
        self.env = dict(os.environ, PATH=folder + os.pathsep + os.environ.get('PATH', ''), **preset['env'], **VARIANTS[variant])

    def __enter__(self):
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(self.command, env=self.env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log)
        deadline = time.monotonic() + 180
        while True:
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.log.seek(0)
                tail = self.log.read().decode(errors='replace')[-2000:]
                self.__exit__()
                raise RuntimeError('llama-server did not start:\n' + tail)
            try:
                if self.request('health', timeout=2)['status'] == 'ok':
                    return self
            except OSError:
                time.sleep(.25)

    def __exit__(self, *_):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(30)
        self.log.close()

    def request(self, path, body=None, timeout=300):
        request = urllib.request.Request(f'http://127.0.0.1:{PORT}/{path}', data=None if body is None else json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)

    def tokenize(self, text):
        return self.request('tokenize', dict(content=text))['tokens']

    def complete(self, tokens, n, timeout=300, **options):
        return self.request('completion', dict(prompt=tokens, n_predict=n, temperature=0, **options), timeout)


def repository_text():
    """Code and prose for prompts: the kernels of this repository."""
    root = Path(__file__).resolve().parents[1]
    return '\n'.join(p.read_text(encoding='utf8') for p in sorted((root / 'kernels').iterdir()))
