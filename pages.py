import os


def raw(name):
    return __loader__.get_data(os.path.join(os.path.dirname(__file__), name))


def page(name):
    return raw(name).replace(b"\r\n", b"\n")


DASHBOARD, APP = page("dashboard.html"), page("app.html")
