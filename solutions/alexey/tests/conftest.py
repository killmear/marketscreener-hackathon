"""Fresh clones run the CPU checks without unpickling external files."""
import os
from pathlib import Path
import pytest


def pytest_collection_modifyitems(config, items):
    directory=Path(__file__).resolve().parents[1]/"artifacts"
    if any(directory.glob("*.joblib")) or os.environ.get("MS_REQUIRE_MODELS")=="1":
        return
    needs=pytest.mark.skip(reason="Requires Unified weights. See the README for setup.")
    for item in items:
        if item.get_closest_marker("weights"):
            item.add_marker(needs)
