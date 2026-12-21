"""Loaded at interpreter start ONLY when this directory is on PYTHONPATH (lane_b.sh and the eval wrappers set it; the stock launcher never does).

If PLE_THREADED_FILE names a patched ple_storage module, register it under the package's own module name BEFORE mlx_vlm imports it, so that
`from .ple_storage import QuantizedMMapNGramEmbedding` in models/qwen4_exp/language.py resolves to the patched class. Nothing installed is modified.
"""
import importlib.util
import os
import sys

_f = os.environ.get("PLE_THREADED_FILE")
if _f:
    try:
        _name = "mlx_vlm.models.qwen4_exp.ple_storage"
        _spec = importlib.util.spec_from_file_location(_name, _f)
        _mod = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = _mod  # before exec: the module's dataclass looks itself up here
        _spec.loader.exec_module(_mod)
        print(f"[ple-inject] patched ple_storage active from {_f} (PLE_READ_THREADS={os.environ.get('PLE_READ_THREADS', '0')})", file=sys.stderr, flush=True)
    except Exception as e:  # never stop the interpreter: the stock module will be used and the banner below says so
        sys.modules.pop("mlx_vlm.models.qwen4_exp.ple_storage", None)
        print(f"[ple-inject] FAILED, stock ple_storage stays in use: {e!r}", file=sys.stderr, flush=True)
