"""``world_v1_win``: a model of the winner alone on top of ``world_v1`` before the weekend
(plan ``docs/plan/WINNER_HEAD_PLAN.md``).

``world_v1`` is fitted to whole finishing orders, in which the winner is one place of about
17. The head is a conditional logit, "which of the starters wins", on six columns of
:mod:`field_features`. Its ridge pulls towards the whole-order weights on the same columns, so
it departs from the order model only where past winners say so. Its P(win) then replaces
``world_v1``'s; the order behind the winner, P(finish) and the log-strengths are unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from f1p.eval.baselines import History, finisher_indices
from f1p.eval.context import EventContext
from f1p.eval.forecast import Forecast, pl_win_probabilities, stable_seed
from f1p.models import field_features, linear_pl
from f1p.models.world_v1 import Signal, WorldV1

FloatArray = NDArray[np.float64]

FEATURES = (
    "rating",
    "lap_pace",
    "race_pace_fast",
    "quali_pace_fast",
    "points_share",
    "finish_logit",
)


def fit_winner_logit(
    samples: Sequence[tuple[FloatArray, int]], *, prior: FloatArray, l2: float
) -> FloatArray:
    """MAP weights of P(car i wins) = softmax(x · w) over every starter, with a
    ``N(prior, 1/l2)`` prior. Each sample is (features n x p, the winner's row)."""
    from scipy.optimize import minimize

    if not samples:
        return prior.copy()
    cars = max(len(x) for x, _ in samples)
    x = np.zeros((len(samples), cars, prior.size))
    mask = np.zeros((len(samples), cars), dtype=bool)
    for r, (a, _) in enumerate(samples):
        x[r, : len(a)] = a
        mask[r, : len(a)] = True
    won = x[np.arange(len(samples)), [w for _, w in samples]]

    def objective(w: FloatArray) -> tuple[float, FloatArray]:
        eta = np.where(mask, x @ w, -np.inf)
        top = eta.max(axis=1, keepdims=True)
        e = np.exp(eta - top)
        total = e.sum(axis=1, keepdims=True)
        ll = float(np.sum(won @ w - top[:, 0] - np.log(total[:, 0])))
        grad = (won - np.einsum("rm,rmp->rp", e / total, x)).sum(axis=0)
        d = w - prior
        return -ll + 0.5 * l2 * float(d @ d), -grad + l2 * d

    return np.asarray(minimize(objective, prior, jac=True, method="L-BFGS-B").x)


@dataclass(frozen=True, slots=True)
class WinnerSignal:
    x: FloatArray  # (cars, FEATURES)
    world: Signal


@dataclass
class WinnerHead:
    name: str = "world_v1_win"
    checkpoints: frozenset[str] = frozenset({"C1"})
    targets: frozenset[str] = frozenset({"race"})
    features: tuple[str, ...] = FEATURES
    training_seasons: int = 16
    l2: float = 10.0
    min_races: int = 40
    _world: WorldV1 = field(default_factory=WorldV1, repr=False)
    # season -> (feature scale, weights on the scaled features)
    _fits: dict[int, tuple[FloatArray, FloatArray] | None] = field(default_factory=dict, repr=False)

    def prepare_signature(self) -> tuple[Any, ...]:
        return ("winner_head", self.features, self._world.prepare_signature())

    def prepare(self, ctx: EventContext) -> WinnerSignal:
        cols = field_features.columns(ctx, self._world)
        x = np.nan_to_num(np.column_stack([cols[k] for k in self.features]))
        return WinnerSignal(x, self._world.prepare(ctx))

    def _fit(self, ctx: EventContext, history: History) -> tuple[FloatArray, FloatArray] | None:
        if ctx.season not in self._fits:
            rows = [
                (sig.x, finisher_indices(c, o))
                for c, sig, o in history
                if isinstance(sig, WinnerSignal)
                and ctx.season - self.training_seasons <= c.season < ctx.season
            ]
            rows = [(x, o) for x, o in rows if o.size >= 5]
            self._fits[ctx.season] = self._train(rows) if len(rows) >= self.min_races else None
        return self._fits[ctx.season]

    def _train(self, rows: list[linear_pl.Sample]) -> tuple[FloatArray, FloatArray]:
        sd = np.concatenate([x for x, _ in rows]).std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        scaled = [(x / sd, o) for x, o in rows]
        n_stages = linear_pl.MAX_STAGES
        order = linear_pl.fit_model(
            scaled,
            prior=np.zeros(len(self.features)),
            n_stages=n_stages,
            l2=1.0,
            basis=linear_pl.smooth_stage_basis(n_stages),
        )
        # the staged model's first temperature is 1, so its weights are the winner's
        w = fit_winner_logit([(x, int(o[0])) for x, o in scaled], prior=order.w, l2=self.l2)
        return sd, w

    def forecast(self, ctx: EventContext, signal: Any, history: History) -> Forecast | None:
        if not isinstance(signal, WinnerSignal):
            return None
        past = [(c, s.world, o) for c, s, o in history if isinstance(s, WinnerSignal)]
        base = self._world.forecast(ctx, signal.world, past)
        fit = self._fit(ctx, history)
        if fit is None or base.log_strength is None:
            return None
        sd, w = fit
        return Forecast.from_log_strength(
            ctx.event_id,
            ctx.checkpoint,
            self.name,
            ctx.drivers,
            base.log_strength,
            n_samples=self._world.n_samples,
            seed=stable_seed(ctx.event_id, ctx.checkpoint, base.model),  # world_v1's own draws
            meta=base.meta | {f"win_{k}": float(v) for k, v in zip(self.features, w, strict=True)},
            p_finish=base.p_finish,
            stage_scales=base.stage_scales,
            components=base.components,
            win_probs=pl_win_probabilities((signal.x / sd) @ w),
        )
