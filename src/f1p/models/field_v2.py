"""``field_v2``: the wide feature table read by a linear Plackett-Luce and a set transformer
(plan ``docs/plan/FIELD_V2_PLAN.md``).

Both members are refitted once a season on the ``training_seasons`` before it, and the
forecast is the mean of their log-strengths and stage temperatures. P(finish) is
:class:`WorldV1`'s calibrated retirement model, unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from f1p.eval.baselines import History, finisher_indices
from f1p.eval.context import EventContext
from f1p.eval.forecast import Forecast
from f1p.models import field_features, linear_pl
from f1p.models.field_net import NetConfig, SetNet, predict, train
from f1p.models.world_v1 import Signal, WorldV1

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FieldSignal:
    x: FloatArray  # (cars, field_features.names(checkpoint))
    world: Signal  # the world model's own signal (for P(finish))


@dataclass(frozen=True, slots=True)
class FieldFit:
    mean: FloatArray
    sd: FloatArray
    linear: linear_pl.PLFit
    net: SetNet | None

    def forecast(self, x: FloatArray, net_weight: float) -> tuple[FloatArray, FloatArray]:
        """(log-strengths, stage log-temperatures) for one race."""
        z = (x - self.mean) / self.sd
        eta = self.linear.log_strength(z[:, : self.linear.w.size])
        eta = eta - eta.mean()
        if self.net is None:
            return eta, self.linear.theta
        other, temp = predict(self.net, z)
        a = net_weight
        return (1 - a) * eta + a * other, (1 - a) * self.linear.theta + a * temp


@dataclass
class FieldV2:
    name: str = "field_v2"
    checkpoints: frozenset[str] = frozenset({"C1", "C4"})
    targets: frozenset[str] = frozenset({"race"})
    training_seasons: int = 16
    l2: float = 20.0
    net_weight: float = 0.5  # 0: the linear member alone
    net: NetConfig = field(default_factory=NetConfig)
    min_races: int = 40
    _world: WorldV1 = field(default_factory=WorldV1, repr=False)
    _fits: dict[tuple[int, str], FieldFit | None] = field(default_factory=dict, repr=False)

    def prepare_signature(self) -> tuple[Any, ...]:
        names = tuple(field_features.names(cp) for cp in sorted(self.checkpoints))
        return ("field_v2", names, self._world.prepare_signature())

    def prepare(self, ctx: EventContext) -> FieldSignal:
        return FieldSignal(field_features.matrix(ctx, self._world), self._world.prepare(ctx))

    def _fit(self, ctx: EventContext, history: History) -> FieldFit | None:
        key = (ctx.season, ctx.checkpoint)
        if key not in self._fits:
            rows = [
                (c, sig, finisher_indices(c, o))
                for c, sig, o in history
                if isinstance(sig, FieldSignal)
                and ctx.season - self.training_seasons <= c.season < ctx.season
            ]
            rows = [r for r in rows if r[2].size >= 5]
            self._fits[key] = self._train(ctx, rows) if len(rows) >= self.min_races else None
        return self._fits[key]

    def _train(self, ctx: EventContext, rows: list[tuple[EventContext, FieldSignal, Any]]) -> Any:
        x = np.concatenate([sig.x for _, sig, _ in rows])
        mean, sd = x.mean(axis=0), x.std(axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        samples = [((sig.x - mean) / sd, o) for _, sig, o in rows]
        p = len(field_features.CAR_FEATURES[ctx.checkpoint])  # race-level columns rank nobody
        n_stages = linear_pl.MAX_STAGES
        linear = linear_pl.fit_model(
            [(z[:, :p], o) for z, o in samples],
            prior=np.zeros(p),
            n_stages=n_stages,
            l2=self.l2,
            basis=linear_pl.smooth_stage_basis(n_stages),
        )
        net = None
        if self.net_weight > 0:
            age = np.array([ctx.season - 1 - c.season for c, _, _ in rows], dtype=float)
            net = train(samples, age, linear, self.net)
        return FieldFit(mean, sd, linear, net)

    def forecast(self, ctx: EventContext, signal: Any, history: History) -> Forecast | None:
        if not isinstance(signal, FieldSignal):
            return None
        fit = self._fit(ctx, history)
        if fit is None:
            return None
        eta, theta = fit.forecast(signal.x, self.net_weight)
        past = [(c, s.world, o) for c, s, o in history if isinstance(s, FieldSignal)]
        base = self._world.forecast(ctx, signal.world, past)
        return Forecast.from_log_strength(
            ctx.event_id,
            ctx.checkpoint,
            self.name,
            ctx.drivers,
            eta,
            meta={"rain": signal.world.rain, "net_weight": self.net_weight},
            p_finish=base.p_finish,
            stage_scales=np.exp(theta),
        )


def linear_only() -> FieldV2:
    """The linear member alone: the ablation that shows what the network adds."""
    return FieldV2(name="field_v2_linear", net_weight=0.0)
