"""Test that runtime execution modules do not import TDC at module import time (Milestone A3a)."""

import subprocess
import sys


def test_no_tdc_import_at_runtime():
    """Verify that importing runtime, evaluation, model, and training modules does not require TDC.

    TDC is used only during offline raw data ingestion (load_raw_drugbank).
    Colab and evaluation environments run from prepackaged data and do not have PyTDC installed.
    """
    check_code = (
        "import sys\n"
        "sys.modules['tdc'] = None\n"  # Any attempt to import tdc will raise ModuleNotFoundError
        "import src.data\n"
        "import src.data.featurisation\n"
        "import src.data.pair_table\n"
        "import src.data.splits\n"
        "import src.eval.metrics\n"
        "import src.eval.runner\n"
        "import src.eval.schema\n"
        "import src.models.baselines.majority\n"
        "import src.models.baselines.morgan_xgb\n"
        "import src.models.baselines.deepddi_style\n"
        "import src.models.baselines.tuning\n"
        "import src.models.gnn.encoder\n"
        "import src.models.gnn.siamese\n"
        "import src.models.gnn.dataset\n"
        "import src.train.trainer\n"
        "print('TDC_IMPORT_FREE_SUCCESS')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", check_code],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, f"Importing modules failed when tdc was unavailable:\n{result.stderr}"
    assert "TDC_IMPORT_FREE_SUCCESS" in result.stdout

