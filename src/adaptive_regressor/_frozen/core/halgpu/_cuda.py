"""Run-time CUDA kernels for halgpu. NVRTC compiles them through torch (torch.cuda._compile_kernel).

No nvcc and no triton are necessary. Each kernel is compiled once per process and kept in a cache.
"""
import os

import torch
import torch.utils.cpp_extension as _ce

# NVRTC needs no CUDA headers for these kernels, but torch asks for CUDA_HOME/include.
# Without a CUDA toolkit we point it to an empty folder in this package.
if _ce.CUDA_HOME is None:
    _ce.CUDA_HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_cuda_home")

_CACHE = {}


def kernel(src, name, shared=0):
    """Compile `name` from `src` once. Set the shared-memory limit when it is above 48 KB."""
    key = (name, hash(src))
    k = _CACHE.get(key)
    if k is None:
        k = torch.cuda._compile_kernel(src, name)
        _CACHE[key] = k
    if shared >= 48 * 1024 and getattr(k, "_max_shared_mem_bytes", 0) < shared:
        k.set_shared_memory_config(shared)
    return k


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("halgpu needs a CUDA device (run it inside a GPU lease)")
    return torch.device("cuda")
