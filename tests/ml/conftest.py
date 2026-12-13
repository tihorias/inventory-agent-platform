"""Make the `inventory_ml` package importable in tests (it lives in ml/)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
