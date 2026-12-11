"""LYRA's tools. Importing this package registers every tool on the global REGISTRY."""

from lyra.tools import apps, files, system, web  # noqa: F401


def warm_up() -> None:
    """Slow one-time set-up, run in the background at start-up so first uses are quick."""
    apps.warm_up()  # Start-menu scan (~2 s)
    web.warm_up()  # HTTP client + TLS context (~1 s)
