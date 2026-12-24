import hashlib
import os
import tempfile
import zipapp
from pathlib import Path

NAMES = ("app.html", "app.py", "cli.py", "core.py", "dashboard.html", "data.py", "demo_data.py", "export.py", "formats.py", "inline.ts", "inline.txt", "install.py", "label.py", "neural.py", "pages.py", "proxy.py", "meaning.bin", "meaning.py")
root = Path(__file__).parent
with tempfile.TemporaryDirectory() as tmp:
    for name in (*NAMES, "__main__.py"):
        if name == "__main__.py":
            (Path(tmp) / name).write_bytes(b"import cli\ncli.main()\n")
        else:
            (Path(tmp) / name).write_bytes((root / name).read_bytes() if name.endswith(".bin") else (root / name).read_bytes().replace(b"\r\n", b"\n"))
        os.utime(Path(tmp) / name, (1767225600, 1767225600))
        os.chmod(Path(tmp) / name, 0o644)
    (root / "dist").mkdir(exist_ok=True)
    out = root / "dist" / "ossify.pyz"
    zipapp.create_archive(tmp, out, interpreter="/usr/bin/env python3", compressed=True)
print(f"{out} {out.stat().st_size:,} bytes sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
