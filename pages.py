from pathlib import Path


def raw(name):
    return (Path(__file__).parent / name).read_bytes()


def page(name):
    return raw(name).replace(b"\r\n", b"\n")


DASHBOARD, APP = page("dashboard.html"), page("app.html")
