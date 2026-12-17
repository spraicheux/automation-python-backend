"""Project-wide pytest configuration.

The regression suite is split into two kinds of test:

  * **Unit tests** — no network, no real database (they use in-memory SQLite and
    mock the OpenAI client). These make up the vast majority and run everywhere,
    including CI.
  * **Integration tests** — marked ``@pytest.mark.integration`` (currently only
    ``tests/test_api_regression.py``). They talk to a *deployed* HTTP API and need
    network access, live data and an admin token, so they cannot run in the
    unit-test / CI environment ("no network, no DB").

Integration tests are **skipped by default** so that running the *complete* suite
(``pytest tests/``) is green and the integration cases show up clearly as
*skipped* rather than as spurious network failures. Opt in with either::

    pytest tests/ --run-integration        # run unit + integration
    pytest tests/ -m integration           # run only integration

CI runs ``pytest tests/ -m "not integration"`` so that every non-integration file
in this directory is included automatically — a new test file can never silently
fall out of CI (the gap that let the recon90/recon91 price-basis regression slip
through unnoticed).
"""
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: test requires a live deployed API (network + data); "
        "skipped by default, enable with --run-integration or -m integration.",
    )


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="run integration tests that require a live deployed API",
    )


def pytest_collection_modifyitems(config, items):
    # Explicit opt-in: --run-integration, or a marker expression that selects
    # integration (`-m integration`) without negating it (`-m "not integration"`).
    markexpr = (config.option.markexpr or "")
    opted_in = config.getoption("--run-integration") or (
        "integration" in markexpr and "not integration" not in markexpr
    )
    if opted_in:
        return
    skip_integration = pytest.mark.skip(
        reason="integration test — needs a live API; pass --run-integration to run it"
    )
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)
