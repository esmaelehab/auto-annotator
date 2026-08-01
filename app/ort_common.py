"""Shared onnxruntime helpers for the local ONNX backends.

Model-agnostic plumbing used by every in-process ONNX Runtime backend
(``app/sam_onnx.py``, ``app/rfdetr_onnx.py``): making the CUDA/cuDNN shared
libraries shipped in the ``nvidia-*`` (and torch) wheels reachable so ORT's
CUDA/TensorRT execution providers load without the caller having to set
``LD_LIBRARY_PATH``/``PATH`` first.

Deliberately imports nothing heavier than the stdlib — in particular it does
*not* import onnxruntime, torch or any model package, so it stays cheap to
import from module scope.
"""

import ctypes
import importlib.util
import os
from pathlib import Path

_libs_preloaded = False
_dll_dir_handles = []              # keep os.add_dll_directory cookies alive (Windows)


def nvidia_lib_dirs():
    """Dirs holding the CUDA/cuDNN shared libs from the nvidia-* (and torch)
    wheels, for the current OS — ``<pkg>/lib`` on Linux, ``<pkg>/bin`` on Windows."""
    subdir = "bin" if os.name == "nt" else "lib"
    dirs = []
    spec = importlib.util.find_spec("nvidia")
    if spec and spec.submodule_search_locations:
        root = Path(list(spec.submodule_search_locations)[0])
        dirs += sorted(p for p in root.glob(f"*/{subdir}") if p.is_dir())
    spec_t = importlib.util.find_spec("torch")
    if spec_t and spec_t.submodule_search_locations:
        tlib = Path(list(spec_t.submodule_search_locations)[0]) / "lib"
        if tlib.is_dir():
            dirs.append(tlib)
    return dirs


def preload_cuda_libs():
    """Make the CUDA/cuDNN libs from the nvidia-* (and torch) wheels reachable so
    onnxruntime's CUDA/TensorRT providers load without a manual PATH/LD_LIBRARY_PATH.

    Linux: dlopen each ``.so`` with RTLD_GLOBAL. Windows: prepend each DLL dir to
    PATH *and* register it via ``os.add_dll_directory`` — onnxruntime resolves its
    CUDA provider DLL's transitive deps (cublasLt, cudnn, …) through the process
    PATH, which Windows reads dynamically; ``add_dll_directory`` alone is not
    always honoured for those. Best-effort — failures fall through to the loader.

    Idempotent: only the first call does any work."""
    global _libs_preloaded
    if _libs_preloaded:
        return
    _libs_preloaded = True
    dirs = nvidia_lib_dirs()
    if os.name == "nt":
        extra = os.pathsep.join(str(d) for d in dirs)
        if extra:
            os.environ["PATH"] = extra + os.pathsep + os.environ.get("PATH", "")
        for d in dirs:
            try:
                _dll_dir_handles.append(os.add_dll_directory(str(d)))
            except OSError:
                pass
    else:
        for d in dirs:
            for so in sorted(d.glob("*.so*")):
                try:
                    ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass
