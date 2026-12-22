from __future__ import annotations

from dataclasses import replace

import numpy as np
import polars as pl
import pytest

pytest.importorskip("torch")

import torch

from f1p.eval import harness
from f1p.eval.baselines import Uniform
from f1p.eval.context import build_contexts
from f1p.eval.forecast import pl_log_likelihood
from f1p.lake.curate_f1db import Curated
from f1p.models import field_features, field_net, linear_pl
from f1p.models.field_v2 import FieldV2, linear_only
from f1p.models.lap_model import DETAIL_FROM, detailed_laps
from f1p.models.world_v1 import WorldV1

SMALL = field_net.NetConfig(width=8, layers=1, heads=2, members=2, steps=15, batch=16)


def _races(n: int, seed: int = 0) -> list[linear_pl.Sample]:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.normal(size=(int(rng.integers(8, 13)), 3))
        eta = 1.5 * x[:, 0] - 0.7 * x[:, 1] + rng.gumbel(size=len(x))
        out.append((x, np.argsort(-eta)[: len(x) - 2]))  # two retirements
    return out


def _linear(samples: list[linear_pl.Sample]) -> linear_pl.PLFit:
    n = linear_pl.MAX_STAGES
    return linear_pl.fit_model(
        samples, prior=np.zeros(3), n_stages=n, l2=5.0, basis=linear_pl.smooth_stage_basis(n)
    )


def test_staged_nll_matches_the_reference_likelihood() -> None:
    (x, order) = _races(1)[0]
    eta = x @ np.array([1.0, -0.5, 0.2])
    b = np.array([-0.4, 0.1])
    scales = np.exp(linear_pl.smooth_stage_basis() @ b)
    pad = np.concatenate([order, np.zeros(len(x) - order.size, dtype=int)])
    got = field_net.staged_nll(
        torch.tensor(eta)[None, None],
        torch.tensor(b)[None, None],
        torch.tensor(pad)[None, None],
        torch.tensor(np.arange(len(x)) < order.size)[None, None],
        torch.ones(1, 1, dtype=torch.float64),
    )
    # retired cars are censored: the reference sees the finishers only
    fin = pl_log_likelihood(eta[order], np.arange(order.size), scales)
    assert float(got) * (order.size - 1) == pytest.approx(-fin, abs=1e-6)


def test_an_untrained_network_is_the_linear_model() -> None:
    samples = _races(30)
    lin = _linear(samples)
    net = field_net.train(samples, np.zeros(30), lin, replace(SMALL, steps=1, lr=1e-12))
    eta, theta = field_net.predict(net, samples[0][0])
    want = lin.log_strength(samples[0][0])
    np.testing.assert_allclose(eta, want - want.mean(), atol=1e-4)
    np.testing.assert_allclose(theta, lin.theta, atol=1e-4)


def test_network_is_deterministic_and_ignores_car_order() -> None:
    samples = _races(30)
    lin = _linear(samples)
    torch.manual_seed(123)
    before = torch.get_rng_state()
    a = field_net.train(samples, np.zeros(30), lin, SMALL)
    assert torch.equal(torch.get_rng_state(), before)  # the caller's stream is untouched
    b = field_net.train(samples, np.zeros(30), lin, SMALL)
    x = samples[3][0]
    eta, theta = field_net.predict(a, x)
    np.testing.assert_array_equal(eta, field_net.predict(b, x)[0])
    flip = np.arange(len(x))[::-1]
    eta_f, theta_f = field_net.predict(a, x[flip])
    np.testing.assert_allclose(eta_f, eta[flip], atol=1e-5)
    np.testing.assert_allclose(theta_f, theta, atol=1e-5)


def test_feature_table_is_complete_and_oriented(curated: Curated) -> None:
    world = WorldV1()
    by = {
        (c.event_id, c.checkpoint): c
        for c, _, _ in build_contexts(curated.tables, seasons=(2026, 2026))
    }
    for cp in ("C1", "C4"):
        ctx = by[("2026-R10", cp)]
        x = field_features.matrix(ctx, world)
        names = field_features.names(cp)
        assert x.shape == (ctx.n, len(names))
        assert np.all(np.isfinite(x))
        for k in field_features.RACE:  # race-level: one value for the whole field
            assert np.ptp(x[:, names.index(k)]) == 0.0
    grid = x[:, names.index("grid")]
    assert grid.max() == 0.0  # pole, the best value
    assert x[:, names.index("front_row")].sum() == 2.0


def test_field_v2_forecasts_and_beats_uniform(curated: Curated) -> None:
    model = FieldV2(net=SMALL, min_races=10)
    lin = linear_only()
    lin.min_races = 10
    res = harness.run(
        curated.tables, [model, lin, Uniform()], seasons=(2026, 2026), keep_forecasts=True
    )
    for name in ("field_v2", "field_v2_linear"):
        for cp in ("C1", "C4"):
            pe = res.per_event.filter((pl.col("model") == name) & (pl.col("checkpoint") == cp))
            assert pe.height == 17
            assert res.compare(name, "uniform", cp, "finisher_pl_loglik").mean_diff > 0
    fc = res.forecasts[("field_v2", "C4", "2026-R17")]
    assert fc.p_win.sum() == pytest.approx(1.0)
    assert fc.p_finish is not None
    assert not np.allclose(fc.p_win, res.forecasts[("field_v2_linear", "C4", "2026-R17")].p_win)


def test_too_little_history_gives_no_forecast(curated: Curated) -> None:
    ctx, _, _ = build_contexts(curated.tables, seasons=(2021, 2021))[0]
    model = FieldV2(net=SMALL)
    assert model.forecast(ctx, model.prepare(ctx), []) is None


def test_simulators_learn_from_the_modern_era_only() -> None:
    laps = pl.DataFrame({"event_id": ["1998-R01", f"{DETAIL_FROM}-R01", "2025-R03"]})
    assert detailed_laps(laps)["event_id"].to_list() == [f"{DETAIL_FROM}-R01", "2025-R03"]
