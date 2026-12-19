"""Jarvis tool belt — Backend.Tools.

The mini cad-forge workshop lives here as sibling packages: cad/ (the
exact-math brain), designs/ (one recipe card per design) and scene/ (the
stage description). Their internal imports are top-level
("from cad.shapes import ...") so design recipe cards stay identical to
the standalone cad-forge project — the package directory is therefore put
on sys.path by this __init__.
"""
import sys
from pathlib import Path

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)