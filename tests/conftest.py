import sys
from pathlib import Path

# The analysis files are scripts, not a package, so tests import them from scripts/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
