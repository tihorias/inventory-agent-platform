"""Make ml/ and the repo root importable; share one fake world across tests."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "ml"), str(ROOT)]


@pytest.fixture(scope="session")
def fake_data():
    from mcp_server.fake_data import FakeInventoryData

    return FakeInventoryData()


@pytest.fixture(autouse=True)
def use_fake(fake_data):
    from mcp_server import server

    server.set_data(fake_data)
    yield
