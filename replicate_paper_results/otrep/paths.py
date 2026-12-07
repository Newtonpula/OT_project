"""Folder paths. Importing this module also makes the folder's `snprep` package importable.

ROOT is this `replicate_paper_results/` folder: it holds `snprep/`, `scripts/`, `data/` and `outputs/`.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT                     # kept for older imports
OUTPUT_DIR = ROOT / 'outputs'

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
