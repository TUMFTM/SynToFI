"""Test modules that read real data (UTD19 is available on request, city graphs are built or
downloaded): not collected where that data is absent, and named in the run summary so the gap is visible."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
#: test module -> the data it reads
NEEDS_DATA = {
    "test_link_recovery.py": ("data/UTD19",),
    "test_detector_edge_match.py": ("data/UTD19", "data/cities/core/madrid_2017_core", "data/cities/core/speyer_2016_core"),
}
collect_ignore = [name for name, need in NEEDS_DATA.items() if not all((ROOT / p).exists() for p in need)]


def pytest_terminal_summary(terminalreporter):
    for name in collect_ignore:
        terminalreporter.write_line(f"NOT RUN (data absent): {name} needs {', '.join(NEEDS_DATA[name])}")
