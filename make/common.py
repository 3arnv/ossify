import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def text():
    import core
    import export
    return "\n\n\n".join(inspect.getsource(f).strip() for f in (core.sort_of, core.norm, core.canon, core.grams, core.features, core.strip, core.failing, export.scrambled)) + "\n"


if __name__ == "__main__":
    (ROOT / "common.txt").write_text(text(), encoding="utf-8", newline="\n")
