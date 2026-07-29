"""SAM 3 point-prompt backend dispatcher.

Two interchangeable backends implement the same interface
(``importable``/``status``/``embed``/``predict``/``clear_cache``/``MULTIMASK_DEFAULT``):

  - ``app.sam_onnx``    — ONNX / TensorRT via onnxruntime, a faithful port of
                          usls' ``Sam3Tracker`` (jamjamjon/usls). Fast, and the
                          default on this branch when its models are present.
  - ``app.sam_pytorch`` — in-process facebookresearch/sam3 (PyTorch).

Selection via the ``SAM_BACKEND`` env var: ``onnx`` | ``pytorch`` | ``auto``
(default). ``auto`` prefers the ONNX backend when onnxruntime *and* the ONNX
model files are present, otherwise falls back to PyTorch. The active backend's
public symbols are re-exported here so callers just do ``from app import sam``.

Importing both backend modules is cheap — torch / onnxruntime are imported
lazily inside each backend, not at module load.
"""

import os

from app import sam_onnx, sam_pytorch

_BACKENDS = {"onnx": sam_onnx, "pytorch": sam_pytorch}


def _select():
    choice = os.environ.get("SAM_BACKEND", "auto").lower()
    if choice in _BACKENDS:
        return _BACKENDS[choice]
    # auto: prefer ONNX when its runtime + models are available
    if sam_onnx.importable()[0]:
        return sam_onnx
    return sam_pytorch


backend = _select()
backend_name = backend.__name__.rsplit(".", 1)[-1]

# Re-export the active backend's interface.
MULTIMASK_DEFAULT = backend.MULTIMASK_DEFAULT
importable = backend.importable
status = backend.status
embed = backend.embed
predict = backend.predict
clear_cache = backend.clear_cache
_mask_to_norm_box = backend._mask_to_norm_box
