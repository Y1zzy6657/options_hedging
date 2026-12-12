from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def replay_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "experiments"))
    import step4_replay
    return step4_replay


@pytest.mark.parametrize("phi", [0., .7])
def test_hac(replay_module, phi):
    x = np.random.default_rng(7).normal(size=100000)
    for i in range(1, len(x)):
        x[i] += phi * x[i-1]
    x += .1
    iid = x.mean() * np.sqrt(len(x)) / x.std()
    inflation = 1 + 2 * sum((1-k/7) * phi**k for k in range(1, 7))
    assert replay_module.nw_t(x) == pytest.approx(iid / np.sqrt(inflation), rel=.02)
    ci = replay_module.block_ci(x[:203])
    np.testing.assert_array_equal(ci, replay_module.block_ci(x[:203]))
    assert ci[0] < x[:203].mean() < ci[1]
