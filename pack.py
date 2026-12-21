import shutil
import tempfile
import zipapp
from pathlib import Path

root = Path(__file__).parent
with tempfile.TemporaryDirectory() as tmp:
    for name in ("cli.py", "core.py", "neural.py", "prepare.py", "proxy.py"):
        shutil.copy(root / name, tmp)
    (root / "out").mkdir(exist_ok=True)
    zipapp.create_archive(tmp, root / "out" / "ossify.pyz", main="cli:main")
