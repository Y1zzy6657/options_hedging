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


def test_missing_vix_keeps_spy(replay_module, tmp_path, monkeypatch):
    import pandas as pd
    monkeypatch.setattr(replay_module, "DATA_DIR", tmp_path)
    dates = pd.bdate_range("2010-01-04", periods=30)
    df = pd.DataFrame(dict(spy=100., irx=0., vix=20.), index=dates)
    df.loc[dates[2], "vix"] = np.nan
    df.to_csv(tmp_path/"spy_vix_daily.csv", index_label="date")
    loaded = replay_module.load_data(True)
    assert loaded.index.equals(dates)
    assert replay_module.replay(loaded, True).equals(replay_module.replay(df))
