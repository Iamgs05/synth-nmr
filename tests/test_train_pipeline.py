import runpy
import subprocess
import sys
from typing import Any
from unittest import mock

import biotite.structure as struc
import numpy as np
import pytest

import synth_nmr.scripts


def _make_dummy_dataset() -> list[Any]:
    structure = struc.AtomArray(3)
    structure.res_id = np.array([1, 2, 3])
    structure.res_name = np.array(["ALA", "GLY", "VAL"])
    structure.chain_id = np.array(["A", "A", "A"])
    structure.atom_name = np.array(["CA", "CA", "CA"])
    structure.coord = np.zeros((3, 3))

    exp_shifts = {1: {"CA": 50.0}, 2: {"CA": 45.0}, 3: {"CA": 60.0}}

    return [(structure, exp_shifts)]


def test_train_gnn_script_execution(mocker: Any, tmp_path: Any) -> None:
    pytest.importorskip("torch")

    # Patch the source module, not train_gnn's own reference: runpy re-executes
    # train_gnn below, and the fresh module re-imports the real loader, which
    # would download every structure in TRAINING_PAIRS into ./data.
    mocker.patch("synth_nmr.data_pipeline.load_matched_dataset", return_value=_make_dummy_dataset())

    test_args = [
        "train_gnn.py",
        "--epochs",
        "1",
        "--batch-size",
        "1",
        "--save-path",
        str(tmp_path / "model.pt"),
    ]
    # Deleting the sys.modules entry permanently left later tests holding a
    # different module object than the one mock.patch re-imported and patched, so
    # their mock did not apply and the real loader downloaded every training
    # structure. Restore just this entry afterwards -- snapshotting all of
    # sys.modules would also revert torch's freshly imported submodules and break
    # its extension registration.
    saved = sys.modules.get("synth_nmr.scripts.train_gnn")
    try:
        with mock.patch.object(sys, "argv", test_args):
            # Clear module from sys.modules to avoid RuntimeWarning when running as script
            sys.modules.pop("synth_nmr.scripts.train_gnn", None)
            runpy.run_module("synth_nmr.scripts.train_gnn", run_name="__main__")
    finally:
        module = saved if saved is not None else sys.modules.get("synth_nmr.scripts.train_gnn")
        if module is not None:
            sys.modules["synth_nmr.scripts.train_gnn"] = module
            # keep the parent package attribute pointing at the same object
            synth_nmr.scripts.train_gnn = module

    assert (tmp_path / "model.pt").exists()


def test_train_gnn_train_function(mocker: Any, tmp_path: Any) -> None:
    pytest.importorskip("torch")
    from synth_nmr.scripts import train_gnn

    # patch.object targets this exact module object, so the mock applies even if
    # another test has reloaded the module under a different identity.
    mocker.patch.object(train_gnn, "load_matched_dataset", return_value=_make_dummy_dataset())

    train_gnn.train(epochs=1, save_path=str(tmp_path / "model2.pt"))
    assert (tmp_path / "model2.pt").exists()


def test_train_gnn_empty_dataset(mocker: Any, caplog: Any) -> None:
    pytest.importorskip("torch")
    from synth_nmr.scripts import train_gnn

    mocker.patch.object(train_gnn, "load_matched_dataset", return_value=[])

    train_gnn.train(epochs=1)
    assert "Empty dataset" in caplog.text


def test_train_gnn_import_error() -> None:
    # This runs the script in a fresh process without torch available
    script = "import sys\nsys.modules['torch'] = None\nimport synth_nmr.scripts.train_gnn\n"
    res = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert res.returncode == 1
    assert "PyTorch and PyTorch Geometric are required" in res.stdout
