"""The serving path must never pull in PyTorch or the rfdetr package.

Installing `rfdetr` drags in torch, which is exactly what the local ONNX backend
exists to avoid. `app/rfdetr_onnx.py` therefore talks to onnxruntime directly and
reads everything it needs out of the ONNX graph; producing that graph from a
.pth is an offline step (scripts/export_rfdetr_onnx.py) the app never imports.

This test fails loudly if that dependency creeps back in — which is easy to do
accidentally, since the env the server runs from (sam3_env) happens to have both
packages installed.
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN = ("torch", "rfdetr")

PROBE = """
import sys
import {module}  # noqa: F401
leaked = sorted(
    m for m in sys.modules
    if m == "torch" or m.startswith("torch.")
    or m == "rfdetr" or m.startswith("rfdetr.")
)
print(",".join(leaked))
"""


def imported_modules(module: str) -> list[str]:
    """Import `module` in a clean interpreter, return any forbidden imports."""
    proc = subprocess.run(
        [sys.executable, "-c", PROBE.format(module=module)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert proc.returncode == 0, f"importing {module} failed:\n{proc.stderr}"
    return [m for m in proc.stdout.strip().split(",") if m]


def test_backend_module_does_not_import_torch():
    assert imported_modules("app.rfdetr_onnx") == []


def test_inference_layer_does_not_import_torch():
    """app.inference imports the backend at module scope — it must stay clean too."""
    assert imported_modules("app.inference") == []


def test_app_startup_does_not_import_torch():
    assert imported_modules("app.main") == []


def test_backend_source_has_no_forbidden_imports():
    """Belt and braces: a lazy `import torch` inside a function would not show up
    above until that function ran."""
    source = (REPO_ROOT / "app" / "rfdetr_onnx.py").read_text(encoding="utf-8")
    for line in source.splitlines():
        stripped = line.strip()
        if not (stripped.startswith("import ") or stripped.startswith("from ")):
            continue
        for name in FORBIDDEN:
            assert not stripped.startswith((f"import {name}", f"from {name}")), (
                f"app/rfdetr_onnx.py must not import {name}: {stripped!r}"
            )
