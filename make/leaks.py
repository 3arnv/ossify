import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MADE = {"rules.py"}
SHARED = "\n".join((ROOT / name).read_text(encoding="utf-8") for name in ("common.txt", "inline.txt", "inline.ts", "LICENSE.txt"))


def lines():
    found = set()
    for path in ROOT.glob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if len(line) > 45 and line not in SHARED and not line.startswith(("import ", "from ")):
                found.add(line.encode())
    return found


def look(folder):
    from PyInstaller.archive.readers import CArchiveReader, ZlibArchiveReader
    wanted, bad = lines(), []
    names = {p.stem for p in ROOT.glob("*.py")}
    for path in Path(folder).rglob("*"):
        if not path.is_file():
            continue
        if path.suffix in (".py", ".pyc", ".c") and path.stem in names and len(path.relative_to(folder).parts) <= 2:
            bad.append(f"{path} is source")
        if path.stat().st_size < 90_000_000 and not any(p in ("torch", "transformers") for p in path.parts):
            data = path.read_bytes()
            bad += [f"{path.name}: {line[:80]!r}" for line in wanted if line in data]
    program = next(p for p in (Path(folder) / "ossify", Path(folder) / "ossify.exe") if p.is_file())
    whole = CArchiveReader(str(program))
    for name in whole.toc:
        if name in names:
            bad.append(f"{name} is inside the program as Python")
        if name.endswith(".pyz"):
            inside = whole.open_embedded_archive(name)
            bad += [f"{n} is inside the program as Python" for n in inside.toc if n in names]
    return len(wanted), bad


if __name__ == "__main__":
    count, bad = look(sys.argv[1])
    if bad:
        raise SystemExit("SOURCE LEAKED:\n" + "\n".join(bad[:40]))
    print(f"looked for {count:,} lines of source, found none")
