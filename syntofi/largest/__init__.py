"""LargeST comparison: SynToFI against KITS, IGNNK and ordinary kriging on Caltrans freeway detectors.

* The only package that reads `data/pems/` (LargeST); it imports no other data-source package, so the
  LargeST inputs cannot leak into the UTD19 pipeline or the reverse. Geometry comes from `syntofi.graph.geometry`.
* Pipeline and commands: `scripts/largest/README.md`. Serves the LargeST results table of the paper.
"""
