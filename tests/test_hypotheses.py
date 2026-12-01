"""Hypothesis tests on stand-in models, so the code is checked without reading TabPFN results."""
import numpy as np
import pandas as pd
import pytest

from tabbias.hypotheses import resemblance, synthetic_tests, verdict


@pytest.mark.parametrize("low,high,direction,expected", [
    (0.12, 0.2, ">", "supported"), (-0.3, -0.15, ">", "refuted"), (-0.05, 0.05, ">", "null"),
    (0.05, 0.2, ">", "inconclusive"), (-0.3, -0.15, "<", "supported"), (0.12, 0.2, "<", "refuted"),
])
def test_verdict(low, high, direction, expected):
    assert verdict(low, high, direction, 0.1) == expected


def stand_in():
    """Classic results with GBDT relabeled as v2 and GP as 3.5."""
    frame = pd.read_csv("results/metrics/classic_synth.csv")
    fake = frame[frame.model.isin(["gbdt", "gp"])].replace({"model": {"gbdt": "tabpfn_v2", "gp": "tabpfn_v35"}})
    return pd.concat([frame, fake])


def test_stand_in_verdicts_are_what_the_classic_numbers_imply():
    table = synthetic_tests(stand_in()).set_index("test")
    assert table.loc["v2: jump share − GP", "verdict"] == "supported"  # GBDT is far sharper than GP
    assert table.loc["3.5: jump share − GP", "verdict"] == "null"  # GP against itself
    assert table.loc["v2: axis alignment − trees", "verdict"] == "null"  # GBDT vs. mean(RF, GBDT): 0.022 < margin
    assert table.loc["3.5 − v2: jump share", "verdict"] == "refuted"  # GP is smoother than GBDT
    assert (table.seeds == 10).all()


def test_resemblance_sign():
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(10):
        p_tree = rng.random(50)
        p_smooth = rng.random(50)
        for model, p in [("rf", p_tree), ("gbdt", p_tree), ("svm", p_smooth), ("mlp", p_smooth),
                         ("gp", p_smooth), ("tabpfn_v2", p_tree + 0.01)]:
            rows += [{"dataset": "covertype", "n": 100, "seed": seed, "model": model, "i": i, "p": v}
                     for i, v in enumerate(p)]
    table = resemblance(pd.DataFrame(rows))
    assert table.closer_to.item() == "tree" and table.matches_role.item()
