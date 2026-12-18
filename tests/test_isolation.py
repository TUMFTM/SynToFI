"""Data-source isolation, checked on the import graph (lazy imports count):

    syntofi/utils                 leaf
    syntofi/graph                 OSM road graphs; imports only syntofi/utils
      ├─ syntofi/utd19            the only package that reads data/UTD19/
      ├─ syntofi/largest          LargeST; independent of UTD19
      └─ syntofi/synthetic        reads graph files from disk, never a data source's code

This layering is what lets synthetic flows be generated for any OpenStreetMap city.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "syntofi"
DATA_SOURCES = ("syntofi.utd19", "syntofi.largest")


def _files(package: str) -> list[Path]:
    return sorted(p for p in (ROOT / package).rglob("*.py") if "__pycache__" not in p.parts)


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            found.update(a.name for a in node.names if a.name.startswith("syntofi."))
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("syntofi.") and node.level == 0:
            found.add(node.module)
    return found


def _offenders(package: str, forbidden: tuple[str, ...]) -> list[str]:
    return [f"{p.relative_to(ROOT.parent)} imports {m}" for p in _files(package) for m in sorted(_imports(p))
            if any(m == f or m.startswith(f + ".") for f in forbidden)]


def test_graph_imports_only_utils():
    bad = [f"{p.relative_to(ROOT.parent)} imports {m}" for p in _files("graph") for m in sorted(_imports(p))
           if not m.startswith(("syntofi.utils", "syntofi.graph"))]
    assert not bad, "\n".join(bad)


def test_synthetic_imports_no_data_source():
    bad = _offenders("synthetic", DATA_SOURCES)
    assert not bad, "\n".join(bad)


def test_data_sources_are_independent():
    bad = _offenders("utd19", ("syntofi.largest",)) + _offenders("largest", ("syntofi.utd19",))
    assert not bad, "\n".join(bad)


def test_only_utd19_reads_the_utd19_directory():
    bad = [str(p.relative_to(ROOT.parent)) for p in sorted(ROOT.rglob("*.py"))
           if "__pycache__" not in p.parts and p.relative_to(ROOT).parts[0] != "utd19" and "data/UTD19" in p.read_text()]
    assert not bad, "\n".join(bad)
