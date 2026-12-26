"""Read tensors straight from GGUF files and unpack single experts with ggml's own dequantizer, as the reference for the benches."""
import ctypes
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch

# ggml type -> name, bytes per block, weights per block
TYPES = {0: ('f32', 4, 1), 8: ('q8_0', 34, 32), 16: ('iq2_xxs', 66, 256), 17: ('iq2_xs', 74, 256), 18: ('iq3_xxs', 98, 256),
         21: ('iq3_s', 110, 256), 22: ('iq2_s', 82, 256), 29: ('iq1_m', 56, 256)}
_SCALARS = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # size of the metadata types
GRIDS = dict(iq3s_grid=('uint32_t', 512), iq3xxs_grid=('uint32_t', 256), iq2s_grid=('uint64_t', 1024), iq2xs_grid=('uint64_t', 512),
             iq2xxs_grid=('uint64_t', 256), iq1s_grid_gpu=('uint32_t', 2048))


class Weights:
    """All tensors of a model, given every file it is split into."""

    def __init__(self, files):
        self.tensors = {}
        for path in files:
            self._index(path)

    def _index(self, path):
        with open(path, 'rb') as f:
            number = lambda kind: struct.unpack('<' + kind, f.read(struct.calcsize('<' + kind)))[0]
            string = lambda: f.read(number('Q')).decode('utf8', 'replace')

            def skip(kind):
                if kind == 8:
                    f.seek(number('Q'), 1)
                elif kind == 9:
                    item, count = number('I'), number('Q')
                    if item == 8:
                        for _ in range(count):
                            f.seek(number('Q'), 1)
                    else:
                        f.seek(count * _SCALARS[item], 1)
                else:
                    f.seek(_SCALARS[kind], 1)

            f.read(8)   # magic, version
            tensors, pairs, alignment = number('Q'), number('Q'), 32
            for _ in range(pairs):
                key, kind = string(), number('I')
                if key == 'general.alignment':
                    alignment = number('I')
                else:
                    skip(kind)
            found = []
            for _ in range(tensors):
                name = string()
                shape = [number('Q') for _ in range(number('I'))]
                found.append((name, number('I'), shape, number('Q')))
            start = (f.tell() + alignment - 1) // alignment * alignment
        data = np.memmap(path, dtype=np.uint8, mode='r')
        for name, kind, shape, offset in found:
            self.tensors[name] = (kind, shape, data[start + offset:])

    def kind(self, name):
        kind = self.tensors[name][0] if name in self.tensors else None
        return TYPES[kind][0] if kind in TYPES else None

    def raw(self, name):
        """The bytes of a tensor on the GPU."""
        kind, shape, data = self.tensors[name]
        _, block, weights = TYPES[kind]
        return torch.from_numpy(np.array(data[:int(np.prod(shape)) // weights * block])).cuda()


class Dequantizer:
    def __init__(self, library):
        if os.name == 'nt':
            os.add_dll_directory(str(Path(library).resolve().parent))
        self.library = ctypes.CDLL(str(Path(library).resolve()))

    def __call__(self, kind, raw, rows, columns):
        function = getattr(self.library, 'dequantize_row_' + kind)
        function.argtypes, function.restype = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64), None
        source, target = raw.cpu().numpy(), np.empty((rows, columns), np.float32)
        function(source.ctypes.data, target.ctypes.data, rows * columns)
        return torch.from_numpy(target).cuda().double()


def grids(ggml_common):
    """The lookup tables of the IQ formats as HIP source."""
    text = Path(ggml_common).read_text(encoding='utf8')
    result = []
    for name, (kind, size) in GRIDS.items():
        table = re.search(r'GGML_TABLE_BEGIN\(%s, %s,.*?\)(.*?)GGML_TABLE_END' % (kind, name), text, re.S)[1]
        values = re.findall(r'0x[0-9a-fA-F]+', table)
        assert len(values) == size, (name, len(values))
        result.append(f'__device__ const {kind} {name}[{size}] = {{{",".join(values)}}};')
    return '\n'.join(result)
