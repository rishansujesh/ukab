"""Regression checks for chronological splits and archived quote representation."""

import numpy as np
from market_residual import fit, predict
from quote_extension import best_quotes, close_price
from search import Parameters, train_idx, tree_inputs


def test_fixed_point_price_representations():
    assert close_price({"close": "0.5100"}) == 0.51
    assert close_price({"close_dollars": "0.5100"}) == 0.51
    assert close_price({"close": 51}) == 0.51
    assert close_price({"close": None}) is None
    a = [{"ts": 1800, "bid": 0.51, "ask": 0.52}, {"ts": 1860, "bid": 0.53, "ask": 0.55}]
    b = [{"ts": 1800, "bid": 0.48, "ask": 0.49}, {"ts": 1860, "bid": 0.46, "ask": 0.48}]
    assert best_quotes(a, b, 1800) == (1800, 0.51, 0.52, 0.48, 0.49)


def test_market_split_holds_out_whole_days_and_future_outcomes():
    days = np.repeat(np.arange("2025-06-01", "2025-08-12", dtype="datetime64[D]"), 3).astype(str)
    market = np.full(len(days), 0.50)
    train, cal = train_idx({"days": days, "kalshi": market}, "2025-08-01", "kalshi", Parameters())
    assert days[train[-1]] < days[cal[0]] <= days[cal[-1]] < "2025-08-01"
    assert len(set(days[train]) & set(days[cal])) == 0


def test_odds_and_offset_match_fighter_orientation():
    x = np.array([[[4.0], [-4.0]], [[2.0], [-2.0]]])
    market, spread, age = np.array([0.7, 0.23]), np.array([0.03, 0.04]), np.array([1.0, 8.0])
    d = dict(x=x, kalshi=market, spread=spread, age=age)
    a, _ = tree_inputs(d, np.arange(2), [0], "kalshi", "odds", True)
    b, margins = tree_inputs(d, np.arange(2), [0], "kalshi", "offset", True)
    assert np.allclose(a[:2, :2], -a[2:, :2])
    assert np.array_equal(a[:2, 2:], a[2:, 2:])
    assert np.allclose(margins["base_margin"][:2], -margins["base_margin"][2:])
    assert np.array_equal(b[:2, 1:], b[2:, 1:])


def test_linear_offset_and_gate_are_symmetric():
    m = np.array([0.21, 0.75, 0.44, 0.69, 0.18, 0.67])
    u = np.array([0.46, 0.62, 0.35, 0.43, 0.35, 0.91])
    elo = np.array([-40, 18, -100, 132, -1, 190])
    spread = np.array([0.02, np.nan, 0.05, 0.09, 0.10, 0.25])
    age = np.array([1, 20, np.nan, 0, 20, 10])
    y = np.array([1, 1, 0, 0, 0, 1])
    for kind in ("offset_linear", "quality_gate", "market_curve"):
        coef = fit(kind, y, m, u, elo, spread, age, 0.02)
        p = predict(kind, coef, m, u, elo, spread, age)
        reverse = predict(kind, coef, 1 - m, 1 - u, -elo, spread, age)
        assert np.allclose(p + reverse, 1, atol=1e-12)
