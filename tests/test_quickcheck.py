import json

from covid_dnns.cli import main


def test_quickcheck_runs_end_to_end(tmp_path):
    assert main(["quickcheck", "--out", str(tmp_path / "qc")]) == 0
    results = tmp_path / "qc" / "results"
    for name in ("MobileNetV2.json", "MobileNet.json", "ensemble_voting_2.json",
                 "ensemble_stacking_2.json"):
        assert (results / name).exists()
    stacking = json.loads((results / "ensemble_stacking_2.json").read_text())
    assert stacking["test"]["n"] == 26 and "validation" in stacking
