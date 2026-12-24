import os
import subprocess
import sys
import venv
from pathlib import Path

HOME = Path(os.environ.get("OSSIFY_HOME") or Path.home() / ".ossify")
PYTHON = HOME / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY = HOME / "env" / "ready"
CPU = ["--index-url", "https://download.pytorch.org/whl/cpu"]


def ready():
    return READY.is_file() and PYTHON.is_file()


def pip(*args):
    return subprocess.call([str(PYTHON), "-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off", *args])


def install():
    if sys.maxsize < 2 ** 32:
        raise SystemExit("this Python is 32-bit and the better model needs 64-bit. Install 64-bit Python from python.org")
    print(f"5% making a private space in {HOME / 'env'}", flush=True)
    READY.unlink(missing_ok=True)
    try:
        venv.create(HOME / "env", with_pip=True, clear=True)
    except (subprocess.CalledProcessError, OSError) as e:
        raise SystemExit(f"could not make a private Python space: {e}\non Ubuntu or Debian run this first: sudo apt install python3-venv")
    print("10% downloading torch, a few hundred MB", flush=True)
    if pip("torch", *(CPU if sys.platform == "linux" else [])) and pip("torch"):
        raise SystemExit(f"could not install torch for Python {sys.version_info[0]}.{sys.version_info[1]}. Check your internet, or try Python 3.12")
    print("80% downloading transformers", flush=True)
    if pip("transformers", "safetensors", "numpy"):
        raise SystemExit("could not install transformers. Check your internet and run setup again")
    if subprocess.call([str(PYTHON), "-c", "import torch, transformers"]):
        raise SystemExit("the install finished but torch does not start on this computer")
    READY.write_text("ok")
    print("100% ready, Ossify will use the better model from now on", flush=True)
