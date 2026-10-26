"""Test fixtures module."""

from pathlib import Path

import pandas as pd

FIXTURES_DIR = Path(__file__).resolve().parent


def load_fixture_drugs() -> pd.DataFrame:
    """Load the 40 fixture drugs dataframe."""
    return pd.read_csv(FIXTURES_DIR / "drugs.csv")


def load_fixture_pairs() -> pd.DataFrame:
    """Load the 300 fixture pairs dataframe."""
    return pd.read_csv(FIXTURES_DIR / "pairs.csv")
