"""Global pytest configuration."""

import faulthandler

import pytest


def pytest_unconfigure(config: pytest.Config) -> None:
    """Dump all thread stacks and exit if the interpreter hangs after the tests finish."""
    # ponytail: diagnostic for the macOS CI job that hangs at exit, remove once the cause is fixed
    faulthandler.dump_traceback_later(120, exit=True)
