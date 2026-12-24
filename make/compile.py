import shutil
import subprocess
import sys
from pathlib import Path

from Cython.Build import cythonize
from Cython.Compiler import Options
from setuptools import Extension, setup

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("app", "cli", "core", "data", "demo_data", "export", "formats", "install", "label", "meaning", "neural", "pages", "proxy")
FILES = ("app.html", "dashboard.html", "inline.ts", "inline.txt", "common.txt", "meaning.bin", "LICENSE.txt", "THIRD_PARTY.txt")
work, out = ROOT / "dist" / "c", ROOT / "dist" / "locked"

if __name__ == "__main__":
    for folder in (work, out):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
    for name in MODULES:
        (work / f"{name}.py").write_bytes((ROOT / f"{name}.py").read_bytes())
    Options.docstrings = False
    import os
    os.chdir(work)
    flags = {"win32": ([], []), "darwin": (["-O2", "-g0"], ["-Wl,-x"])}.get(sys.platform, (["-O2", "-g0"], ["-s"]))
    parts = [Extension(name, [f"{name}.py"], extra_compile_args=flags[0], extra_link_args=flags[1]) for name in MODULES]
    setup(name="ossify", script_args=["build_ext", "--build-lib", str(out), "--build-temp", str(work / "t"), "--parallel", "4"],
          ext_modules=cythonize(parts, compiler_directives={"language_level": 3, "binding": True, "emit_code_comments": False}, nthreads=0))
    for name in FILES:
        shutil.copy(ROOT / name, out / name)
    if sys.platform == "darwin":
        for lib in out.glob("*.so"):
            subprocess.run(["strip", "-x", str(lib)], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", str(lib)], check=True)
    made = sorted(p.name for p in out.iterdir())
    if any(p.endswith((".py", ".c", ".pyc")) for p in made) or len(made) != len(MODULES) + len(FILES):
        raise SystemExit(f"unexpected files: {made}")
    print("\n".join(made))
