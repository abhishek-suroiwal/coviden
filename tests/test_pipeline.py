import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from coviden import cli, registry
from coviden.config import Config, load_config

REPO = Path(__file__).resolve().parent.parent


def test_train_then_ensembles_run_each_network_once(cfg, monkeypatch):
    from coviden import train

    names = ["MobileNet", "MobileNetV2"]
    quick = dataclasses.replace(cfg, epochs=1)
    for name in names:
        assert train.train_network(name, quick, verbose=0)["test"]["n"] == 26
    predictions = train.Predictions(quick)
    voting = train.run_ensemble("voting", names, quick, predictions)
    assert voting["test"]["n"] == 26 and predictions.runs == 2
    stacking = train.run_ensemble("stacking", names, quick, predictions)
    assert stacking["validation"]["n"] == 32
    assert predictions.runs == 6  # two more image sets for each network, the test set is reused

    again = train.Predictions(quick)  # a new session reads the files
    assert train.run_ensemble("stacking", names, quick, again)["test"] == stacking["test"]
    assert again.runs == 0

    train.train_network("MobileNet", dataclasses.replace(quick, seed=1), verbose=0)
    after = train.Predictions(quick)  # a retrained network is run again
    train.run_ensemble("voting", names, quick, after)
    assert after.runs == 1


def test_an_untrained_network_gives_a_clear_error(cfg, tmp_path, capsys):
    args = ["ensemble", "voting", "--size", "3", "--run-dir", str(tmp_path)]
    args += ["--image-dir", cfg.image_dir, "--test-split", cfg.test_split]
    assert cli.main(args) == 2
    assert "coviden train VGG16" in capsys.readouterr().err


def test_the_2020_settings_file_matches_the_defaults():
    assert load_config(REPO / "configs" / "2020.toml") == Config()


def test_an_unknown_setting_is_refused(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("epoch = 3\n")
    with pytest.raises(ValueError, match="epoch"):
        load_config(path)


def test_the_demo_will_not_clear_a_folder_it_did_not_make(tmp_path, capsys):
    (tmp_path / "mine.txt").write_text("keep")
    assert cli.main(["demo", "--out", str(tmp_path)]) == 2
    assert (tmp_path / "mine.txt").read_text() == "keep"


def test_light_commands_do_not_load_tensorflow():
    code = (
        "import sys; from coviden import cli; cli.main(['networks']); cli.main(['results']);"
        "sys.exit('tensorflow' in sys.modules or 'keras' in sys.modules)"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    assert subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env).returncode == 0


def test_score_files_hold_the_settings(cfg):
    path = cfg.score_dir / "voting-2.json"
    if not path.exists():
        pytest.skip("written by the pipeline test")
    saved = json.loads(path.read_text())
    assert saved["config"]["input_size"] == 64
    assert set(saved["networks"]) <= set(registry.NETWORKS)
