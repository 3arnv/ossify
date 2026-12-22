import os


def page(name):
    return __loader__.get_data(os.path.join(os.path.dirname(__file__), name))


DASHBOARD, APP = page("dashboard.html"), page("app.html")
