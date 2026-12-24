import os
import sys
from pathlib import Path

LICENSE = "1.0"
LICENSE_URL = "https://tryossify.com/license.html"
HOME = Path(os.environ.get("OSSIFY_HOME") or Path.home() / ".ossify")
CERTS = ("/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem", "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/ssl/cert.pem")


def frozen():
    return bool(getattr(sys, "frozen", False))


def command(*args):
    return [sys.executable, *([] if frozen() else [str(Path(__file__).parent / "cli.py")]), *args]


def outside():
    env = dict(os.environ)
    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        before = env.pop(name + "_ORIG", None)
        if before is not None:
            env[name] = before
        elif frozen():
            env.pop(name, None)
    return env


def trust():
    if not frozen() or sys.platform == "win32" or os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return
    found = next((path for path in CERTS if os.path.isfile(path)), None)
    if not found:
        import certifi
        found = certifi.where()
    os.environ["SSL_CERT_FILE"] = found


def agreed():
    try:
        return (HOME / "license").read_text(encoding="utf-8").strip() == LICENSE
    except OSError:
        return False


def agree():
    HOME.mkdir(parents=True, exist_ok=True)
    (HOME / "license").write_text(LICENSE, encoding="utf-8")


def install(every=False):
    import neural
    if not neural.available():
        raise SystemExit("this copy of Ossify has no small model engine. Get the full one from https://tryossify.com/docs.html#install")
    for source, size in ((neural.ENGLISH, 130), *(((neural.OTHER, 490),) if every else ())):
        print(f"getting {source}, about {size} MB", flush=True)
        neural.load(source)
        neural.style_of(source)
    print("ready. Training now works with no internet", flush=True)
