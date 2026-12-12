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


def test_constant_spot_replay(replay_module):
    import pandas as pd
    from bs import bs_price
    dates = pd.bdate_range("2010-01-04", periods=50)
    df = pd.DataFrame(dict(spy=100., irx=0., vix=20.), index=dates)
    out = replay_module.replay(df)
    assert list(out.days) == [30, 30]
    np.testing.assert_allclose(out.pnl_pct, bs_price(100, 100, 30/365, 0, .2))
    assert (out.realized == 0).all()


def test_two_steps_interest(monkeypatch):
    import hedge
    monkeypatch.setattr(hedge, "bs_price", lambda *args: 8.)
    deltas = iter([.5, .75])
    monkeypatch.setattr(hedge, "bs_delta", lambda *args: next(deltas))
    # S: 100 -> 110 -> 121, cash grows by 10% before each trade.
    got = hedge.delta_hedge(.2, 0., 2, n_paths=1, r=np.log(1.1), T=2, cost_per_share=.01)
    cash1 = (8 - 50 - .005)*1.1 - 27.5 - .0025
    assert got[0] == pytest.approx(cash1*1.1 + .75*121 - .0075 - 21)


def test_rate_failure_and_cross(replay_module, monkeypatch):
    import pandas as pd
    import sys
    import types
    import step2_smile as smile

    class Ticker:
        def __init__(self, symbol):
            self.symbol = symbol

        def history(self, **kwargs):
            if self.symbol == "^IRX":
                raise OSError()
            return pd.DataFrame({"Close": [100.]})

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=Ticker))
    with pytest.raises(RuntimeError, match="IRX"):
        smile.fetch_snapshot()
    meta = dict(spot=100., r=0., fetched_at="2020-01-02T16:00:00Z")
    chain = pd.DataFrame(dict(kind=["call", "put"], expiry="2020-02-21",
                              lastTradeDate=meta["fetched_at"], strike=100.,
                              bid=2., ask=3., impliedVolatility=.2))
    crossed = chain.iloc[[0]].assign(bid=900., ask=500.)
    clean = smile.build_smiles(chain, meta)
    assert len(clean[0]) == 1
    dirty = smile.build_smiles(pd.concat([chain, crossed]), meta)
    pd.testing.assert_frame_equal(clean[0], dirty[0])
