"""LazyPass for CTCF read imbalance and sequence-based allelic prediction."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# The paper scripts use this same directory, which can be a storage symlink.
ASSETS_ROOT = (PROJECT_ROOT / "assets").resolve()
CKPT_ROOT = ASSETS_ROOT / "checkpoints"
DATA_ROOT = ASSETS_ROOT / "datasets"
FEAT_ROOT = ASSETS_ROOT / "features"
RESULTS_ROOT = ASSETS_ROOT / "results"

__version__ = "1.0.0"
