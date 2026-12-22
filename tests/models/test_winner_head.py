from __future__ import annotations

import numpy as np
import polars as pl

from f1p.eval import harness
from f1p.eval.baselines import Uniform
from f1p.eval.context import build_contexts
from f1p.eval.forecast import (
    Forecast,
    pl_sample_orders,
    position_matrix,
    reweighted_position_matrix,
)
from f1p.lake.curate_f1db import Curated
from f1p.models.registry import published_model
from f1p.models.winner_head import WinnerHead, fit_winner_logit
from f1p.models.world_v1 import WorldV1


def test_reweighting_sets_the_winner_and_keeps_the_order_behind() -> None:
    rng = np.random.default_rng(0)
    orders = pl_sample_orders(np.array([2.0, 1.0, 0.0, -0.5, -1.0]), 20_000, rng)
    target = np.array([0.2, 0.5, 0.2, 0.06, 0.04])
    got = reweighted_position_matrix(orders, target)
    np.testing.assert_allclose(got[:, 0], target, atol=1e-12)
    np.testing.assert_allclose(got.sum(axis=0), 1.0)
    np.testing.assert_allclose(got.sum(axis=1), 1.0)
    # a mixture over the winner of the sampled orders with that winner
    want = sum(target[i] * position_matrix(orders[orders[:, 0] == i], 5) for i in range(5))
    np.testing.assert_allclose(got, want, atol=1e-12)
    # asking for the sampled frequencies changes nothing
    plain = position_matrix(orders, 5)
    np.testing.assert_allclose(reweighted_position_matrix(orders, plain[:, 0]), plain)


def test_a_car_that_never_won_a_sample_still_gets_its_share() -> None:
    orders = np.array([[0, 1, 2], [0, 2, 1]])
    got = reweighted_position_matrix(orders, np.array([0.9, 0.1, 0.0]))
    np.testing.assert_allclose(got[:, 0], [0.9, 0.1, 0.0])
    np.testing.assert_allclose(got.sum(axis=0), 1.0)
    np.testing.assert_allclose(got.sum(axis=1), 1.0)


def test_winner_logit_recovers_weights_and_obeys_its_prior() -> None:
    rng = np.random.default_rng(1)
    true = np.array([1.5, -0.8])
    samples = []
    for _ in range(4_000):
        x = rng.normal(size=(int(rng.integers(8, 14)), 2))
        samples.append((x, int(np.argmax(x @ true + rng.gumbel(size=len(x))))))
    np.testing.assert_allclose(fit_winner_logit(samples, prior=np.zeros(2), l2=1.0), true, atol=0.1)
    prior = np.array([0.3, 0.3])
    np.testing.assert_allclose(
        fit_winner_logit(samples[:50], prior=prior, l2=1e9), prior, atol=1e-3
    )
    np.testing.assert_array_equal(fit_winner_logit([], prior=prior, l2=1.0), prior)


def test_only_the_winner_changes(curated: Curated) -> None:
    head = WinnerHead(min_races=10)
    res = harness.run(
        curated.tables,
        [head, WorldV1(), Uniform()],
        seasons=(2026, 2026),
        history_from=2021,
        keep_forecasts=True,
    )
    pe = res.per_event.filter(pl.col("model") == "world_v1_win")
    assert pe["checkpoint"].unique().to_list() == ["C1"]
    assert pe.height == 17
    assert res.compare("world_v1_win", "uniform", "C1", "winner_logloss").mean_diff < 0
    assert res.compare("world_v1_win", "world_v1", "C1", "finisher_pl_loglik").mean_diff == 0
    key = ("C1", "2026-R17")
    fc: Forecast = res.forecasts[("world_v1_win", *key)]
    base: Forecast = res.forecasts[("world_v1", *key)]
    assert not np.allclose(fc.p_win, base.p_win)
    np.testing.assert_allclose(fc.position_probs[:, 0], fc.p_win, atol=1e-12)
    assert fc.p_finish is not None
    assert base.p_finish is not None
    np.testing.assert_array_equal(fc.p_finish, base.p_finish)


def test_fits_on_earlier_seasons_only(curated: Curated) -> None:
    head = WinnerHead(min_races=10)
    rows = [
        (c, head.prepare(c), o)
        for c, o, _ in build_contexts(curated.tables, seasons=(2021, 2026), checkpoints=("C1",))
    ]
    ctx, sig, _ = rows[-1]
    past = [r for r in rows if r[0].season < 2026]
    want = head.forecast(ctx, sig, past)
    again = WinnerHead(min_races=10).forecast(ctx, sig, rows)  # this season's results as well
    assert want is not None
    assert again is not None
    np.testing.assert_array_equal(want.p_win, again.p_win)
    assert WinnerHead().forecast(ctx, sig, []) is None


def test_the_tilt_recovers_the_published_odds() -> None:
    """The What-if Lab multiplies the order model's P(win) by exp(tilt)."""
    ls = np.array([1.5, 1.0, 0.2, -0.4, -1.0])
    kwargs = {"p_finish": np.full(5, 0.9), "stage_scales": np.array([1.4, 1.1]), "seed": 3}
    base = Forecast.from_log_strength("e", "C1", "m", tuple("abcde"), ls, **kwargs)
    assert base.win_tilt is None
    target = np.array([0.3, 0.4, 0.15, 0.1, 0.05])
    fc = Forecast.from_log_strength("e", "C1", "m", tuple("abcde"), ls, win_probs=target, **kwargs)
    assert fc.win_tilt is not None
    p = base.p_win * np.exp(fc.win_tilt)
    np.testing.assert_allclose(p / p.sum(), target, atol=1e-9)


def test_history_covers_the_training_window(curated: Curated) -> None:
    assert harness.history_reach(WinnerHead()) == 16
    assert harness.history_reach(WorldV1()) == 8
    assert harness.EventForecaster(curated.tables, WinnerHead(), "C1").history_seasons == 16
    fixed = harness.EventForecaster(curated.tables, WinnerHead(), "C1", history_seasons=3)
    assert fixed.history_seasons == 3


def test_published_models() -> None:
    assert published_model("race", "C1") == "world_v1_win"
    assert published_model("race", "C4") == "world_v1"
    assert published_model("quali", "C1") == published_model("quali", "C2") == "quali_v1"
