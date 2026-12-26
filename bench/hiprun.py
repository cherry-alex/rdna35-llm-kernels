"""Compile a HIP source string with hipRTC and launch its kernels on torch tensors.

Uses the ROCm libraries that the PyTorch wheels bring along (package _rocm_sdk_core), so no ROCm install is needed.
"""
import ctypes
import importlib.util
import os
from pathlib import Path

import torch

P, I, F, Z = ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_size_t
# hipFunction_attribute
MAX_THREADS, LDS_BYTES, SCRATCH_BYTES, VGPRS = 0, 1, 3, 4


def _libraries():
    spec = importlib.util.find_spec('_rocm_sdk_core')
    if spec is None:
        raise RuntimeError('PyTorch with bundled ROCm wheels is required')
    root = Path(next(iter(spec.submodule_search_locations)))
    if os.name == 'nt':
        folder = root / 'bin'
        os.add_dll_directory(str(folder))
        rtc = next(p for p in folder.glob('hiprtc*.dll') if 'builtins' not in p.name)
        hip = next(folder.glob('amdhip64*.dll'))
    else:
        folder = root / 'lib'
        rtc, hip = folder / 'libhiprtc.so', folder / 'libamdhip64.so'
    return ctypes.CDLL(str(rtc)), ctypes.CDLL(str(hip))


class Module:
    """Kernels are named by C++ expressions such as 'gemm<true, 3>'."""

    def __init__(self, source, kernels, arch='gfx1150', options=()):
        torch.cuda.current_device()   # creates the context
        self.rtc, self.hip = _libraries()
        prog = P()
        self._rtc('hiprtcCreateProgram', ctypes.byref(prog), source.encode(), b'bench.hip', 0, None, None)
        for name in kernels:
            self._rtc('hiprtcAddNameExpression', prog, name.encode())
        args = [f'--offload-arch={arch}'.encode(), b'-O3', b'-std=c++17', *[o.encode() for o in options]]
        code = self.rtc.hiprtcCompileProgram(prog, len(args), (ctypes.c_char_p * len(args))(*args))
        if code:
            size = Z()
            self._rtc('hiprtcGetProgramLogSize', prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value + 1)
            self._rtc('hiprtcGetProgramLog', prog, log)
            raise RuntimeError(log.value.decode(errors='replace')[:4000])
        size = Z()
        self._rtc('hiprtcGetCodeSize', prog, ctypes.byref(size))
        self.code = ctypes.create_string_buffer(size.value)
        self._rtc('hiprtcGetCode', prog, self.code)
        module = P()
        self._hip('hipModuleLoadData', ctypes.byref(module), self.code)
        self.kernels = {}
        for name in kernels:
            lowered, function = ctypes.c_char_p(), P()
            self._rtc('hiprtcGetLoweredName', prog, name.encode(), ctypes.byref(lowered))
            self._hip('hipModuleGetFunction', ctypes.byref(function), module, lowered.value)
            self.kernels[name] = function
        self._rtc('hiprtcDestroyProgram', ctypes.byref(prog))

    def _rtc(self, name, *args):
        code = getattr(self.rtc, name)(*args)
        if code:
            raise RuntimeError(f'{name}: error {code}')

    def _hip(self, name, *args):
        code = getattr(self.hip, name)(*args)
        if code:
            raise RuntimeError(f'{name}: error {code}')

    def attribute(self, name, which):
        value = I()
        self._hip('hipFuncGetAttribute', ctypes.byref(value), which, self.kernels[name])
        return value.value

    def resources(self, name):
        return dict(vgprs=self.attribute(name, VGPRS), scratch_bytes=self.attribute(name, SCRATCH_BYTES),
                    lds_bytes=self.attribute(name, LDS_BYTES))

    def launch(self, name, groups, threads, *args):
        """groups = (x, y); args are torch tensors (passed as pointers) or ctypes values."""
        values = [P(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args]
        pointers = (P * len(values))(*[ctypes.cast(ctypes.byref(v), P) for v in values])
        stream = P(torch.cuda.current_stream().cuda_stream)
        self._hip('hipModuleLaunchKernel', self.kernels[name], groups[0], groups[1], 1, threads, 1, 1, 0, stream, pointers, None)
