"""Every module of the package imports: a missing internal or external dependency fails, never skips."""
import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "syntofi"


def _modules() -> list[str]:
    return sorted(".".join(p.relative_to(ROOT.parent).with_suffix("").parts) for p in ROOT.rglob("*.py")
                  if p.name != "__init__.py" and "__pycache__" not in p.parts)


@pytest.mark.parametrize("module", _modules())
def test_module_imports(module: str):
    importlib.import_module(module)
