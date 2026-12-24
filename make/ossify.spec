import ast
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = Path(SPECPATH).parent
sys.path.insert(0, SPECPATH)
from compile import FILES, MODULES

LOCKED = ROOT / "dist" / "locked"
sys.path.insert(0, str(LOCKED))
KEEP = ("auto", "bert", "xlm_roberta", "roberta", "encoder_decoder", "vision_encoder_decoder", "vision_text_dual_encoder")

wanted = set(MODULES)
for name in MODULES:
    for node in ast.walk(ast.parse((ROOT / f"{name}.py").read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            wanted |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            wanted.add(node.module)


def useful(name):
    parts = name.split(".")
    return parts[:2] != ["transformers", "models"] or len(parts) < 3 or parts[2] in KEEP


wanted |= {f"transformers.models.{m}" for m in KEEP} | {"transformers.models.bert.modeling_bert", "transformers.models.bert.tokenization_bert", "transformers.models.xlm_roberta.tokenization_xlm_roberta",
           "transformers.models.bert.configuration_bert", "transformers.models.xlm_roberta.modeling_xlm_roberta", "transformers.models.xlm_roberta.configuration_xlm_roberta", "tokenizers", "safetensors.torch"}

a = Analysis(
    [str(ROOT / "make" / "start.py")],
    pathex=[str(LOCKED)],
    datas=[(str(LOCKED / name), ".") for name in FILES] + collect_data_files("kernels") + copy_metadata("kernels"),
    hiddenimports=sorted(wanted),
    excludes=["tkinter", "matplotlib", "PIL", "pytest", "IPython", "tensorboard", "torchvision", "torchaudio", "pandas", "scipy", "sklearn", "setuptools", "pip", "Cython", "openpyxl", "caffe2"],
    noarchive=False,
)
if any("codecut" in str(src) and str(src).endswith(".py") and "start.py" not in str(src) for _, src, _ in [*a.pure, *a.datas] if src):
    raise SystemExit("source files got into the bundle")
OUT = ("torch/include/", "torch/share/", "torch/test/", "torch/bin/", "torch/testing/", "torch/utils/tensorboard/")


def needed(row):
    parts = row[0].replace("\\", "/").split("/")
    if "/".join(parts).startswith(OUT) and parts[-1] != "torch_shm_manager":
        return False
    return parts[:2] != ["transformers", "models"] or len(parts) < 4 or parts[2] in KEEP or parts[3] == "__init__.py"


a.datas, a.binaries = [d for d in a.datas if needed(d)], [d for d in a.binaries if needed(d)]
a.pure = [d for d in a.pure if useful(d[0])]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="ossify", console=True, upx=False,
          icon=str(ROOT / "make" / "ossify.ico") if sys.platform == "win32" else None)
coll = COLLECT(exe, a.binaries, a.datas, name="ossify", upx=False)
