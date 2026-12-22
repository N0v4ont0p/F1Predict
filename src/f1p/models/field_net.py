"""A set transformer trained on the staged Plackett-Luce likelihood (plan FIELD_V2).

A race is a *set* of cars: attention runs across the field, so what a feature is worth can
depend on who else is there, and the output does not depend on the order cars are listed in.
Each car gets ``η = x · w + net(x, field)`` and each race its own stage-temperature curve. The
linear part and the temperatures start at a fitted :mod:`linear_pl` model and the network's
output starts at 0, so training begins at the linear model and learns only what it misses.

An ensemble of ``members`` networks is trained at once as one batched tensor program. PyTorch
is the optional ``learned`` extra; importing this module needs it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor, nn
from torch.nn import functional as F

from f1p.models import linear_pl

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class NetConfig:
    width: int = 32
    layers: int = 2
    heads: int = 4
    dropout: float = 0.2
    members: int = 8
    steps: int = 120
    batch: int = 96
    lr: float = 3e-3
    weight_decay: float = 0.02
    anchor: float = 0.03  # pull of the linear part towards its starting weights
    noise: float = 0.1  # input noise, in standard deviations
    half_life: float = 6.0  # seasons
    seed: int = 0


class SetNet(nn.Module):
    """``members`` independent networks; every parameter has a leading member axis."""

    def __init__(self, p: int, cfg: NetConfig) -> None:
        super().__init__()
        e, d, n = cfg.members, cfg.width, cfg.layers
        self.cfg = cfg

        def init(rows: int, cols: int, gain: float = 1.0) -> nn.Parameter:
            return nn.Parameter(torch.randn(e, rows, cols) * gain / rows**0.5)

        self.w = nn.Parameter(torch.zeros(e, p))
        self.b = nn.Parameter(torch.zeros(e, 2))
        self.embed = init(p, d)
        self.bias = nn.Parameter(torch.zeros(e, 1, 1, d))
        self.query = nn.ParameterList([init(d, d) for _ in range(n)])
        self.key = nn.ParameterList([init(d, d) for _ in range(n)])
        self.value = nn.ParameterList([init(d, d) for _ in range(n)])
        self.join = nn.ParameterList([init(d, d, 0.1) for _ in range(n)])
        self.up = nn.ParameterList([init(d, 2 * d) for _ in range(n)])
        self.down = nn.ParameterList([init(2 * d, d, 0.1) for _ in range(n)])
        self.out = nn.Parameter(torch.zeros(e, d, 1))
        self.temp = nn.Parameter(torch.zeros(e, d, 2))

    def forward(self, x: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """``x`` (member, race, car, feature) and ``mask`` (member, race, car) to centred
        log-strengths and the two temperature coefficients of each race."""
        e, races, cars, _ = x.shape
        d, heads = self.cfg.width, self.cfg.heads

        def mul(a: Tensor, w: Tensor) -> Tensor:
            return torch.einsum("ermi,eij->ermj", a, w)

        def drop(a: Tensor) -> Tensor:
            return F.dropout(a, self.cfg.dropout, self.training)

        def split(a: Tensor) -> Tensor:
            return a.reshape(e * races, cars, heads, -1).transpose(1, 2)

        attend = mask.reshape(e * races, 1, 1, cars)
        h = F.gelu(mul(drop(x), self.embed) + self.bias)
        for q, k, v, o, up, down in zip(
            self.query, self.key, self.value, self.join, self.up, self.down, strict=True
        ):
            a = F.layer_norm(h, (d,))
            z = F.scaled_dot_product_attention(
                split(mul(a, q)), split(mul(a, k)), split(mul(a, v)), attn_mask=attend
            )
            h = h + drop(mul(z.transpose(1, 2).reshape(e, races, cars, d), o))
            h = h + drop(mul(F.gelu(mul(F.layer_norm(h, (d,)), up)), down))
        h = F.layer_norm(h, (d,))
        eta = torch.einsum("ermp,ep->erm", x, self.w) + mul(h, self.out)[..., 0]
        n = mask.sum(-1, keepdim=True)
        eta = eta - (eta * mask).sum(-1, keepdim=True) / n
        field = (h * mask[..., None]).sum(2) / n
        return eta, self.b[:, None] + torch.einsum("erd,edk->erk", field, self.temp)


def staged_nll(
    eta: Tensor, temp: Tensor, order: Tensor, finished: Tensor, weight: Tensor
) -> Tensor:
    """Weighted mean negative staged Plackett-Luce log-likelihood per place, summed over
    members. ``order`` lists the finishers best first, padded where ``finished`` is false."""
    k = torch.arange(order.shape[-1], dtype=eta.dtype) / 10.0
    scale = torch.exp((temp[..., :1] * k + temp[..., 1:] * k * k).clamp(-3, 3))
    ranked = torch.gather(eta, 2, order)
    place = torch.arange(order.shape[-1])
    left = (place[None, :] >= place[:, None]) & finished[..., None, :]
    options = (scale[..., None] * ranked[..., None, :]).masked_fill(~left, -1e9)
    chosen = finished & (place < finished.sum(-1, keepdim=True) - 1)
    ll = ((scale * ranked - torch.logsumexp(options, -1)) * chosen).sum(-1)
    return -(ll * weight).sum() / (chosen.sum(-1) * weight).sum() * eta.shape[0]


def _pack(xs: Sequence[FloatArray], cars: int) -> tuple[Tensor, Tensor]:
    x = np.zeros((len(xs), cars, xs[0].shape[1]), dtype=np.float32)
    mask = np.zeros((len(xs), cars), dtype=bool)
    for i, a in enumerate(xs):
        x[i, : len(a)] = np.clip(a, -5.0, 5.0)
        mask[i, : len(a)] = True
    return torch.from_numpy(x), torch.from_numpy(mask)


def train(
    samples: Sequence[linear_pl.Sample],
    age: FloatArray,
    start: linear_pl.PLFit,
    cfg: NetConfig,
) -> SetNet:
    """Fit the ensemble on standardised ``samples`` (``age`` in seasons, 0 for the latest).
    ``start`` is a linear fit on the first ``len(start.w)`` features. The caller's random
    state is left untouched."""
    xs = [x for x, _ in samples]
    cars = max(len(x) for x in xs)
    x, mask = _pack(xs, cars)
    order = torch.zeros((len(xs), cars), dtype=torch.long)
    finished = torch.zeros((len(xs), cars), dtype=torch.bool)
    for i, (_, o) in enumerate(samples):
        order[i, : o.size] = torch.as_tensor(o, dtype=torch.long)
        finished[i, : o.size] = True
    weight = torch.as_tensor(0.5 ** (age / cfg.half_life), dtype=torch.float32)
    basis = linear_pl.smooth_stage_basis(start.theta.size)
    curve = np.linalg.lstsq(basis, start.theta, rcond=None)[0]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        net = SetNet(x.shape[-1], cfg)
        with torch.no_grad():
            net.w[:, : start.w.size] = torch.as_tensor(start.w, dtype=torch.float32)
            net.b[:] = torch.as_tensor(curve, dtype=torch.float32)
        anchor = net.w.detach().clone()
        linear = [net.w, net.b]
        rest = [q for n, q in net.named_parameters() if n not in ("w", "b")]
        opt = torch.optim.AdamW(
            [
                {"params": linear, "weight_decay": 0.0},
                {"params": rest, "weight_decay": cfg.weight_decay},
            ],
            lr=cfg.lr,
            betas=(0.9, 0.98),
        )
        plan = torch.optim.lr_scheduler.OneCycleLR(
            opt, cfg.lr, total_steps=cfg.steps, pct_start=0.2
        )
        net.train()
        for _ in range(cfg.steps):
            pick = torch.stack([torch.randperm(len(xs))[: cfg.batch] for _ in range(cfg.members)])
            noisy = x[pick] + cfg.noise * torch.randn(*pick.shape, *x.shape[1:])
            eta, temp = net(noisy, mask[pick])
            loss = staged_nll(eta, temp, order[pick], finished[pick], weight[pick])
            loss = loss + cfg.anchor * ((net.w - anchor) ** 2).sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), float(cfg.members))
            opt.step()
            plan.step()
    return net.eval()


def predict(net: SetNet, x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The ensemble's mean log-strengths and stage log-temperatures for one race."""
    a, mask = _pack([x], len(x))
    e = net.cfg.members
    with torch.no_grad():
        eta, temp = net(a.expand(e, *a.shape), mask.expand(e, *mask.shape))
    b = temp[:, 0].double().mean(0).numpy()
    return eta[:, 0].double().mean(0).numpy(), linear_pl.smooth_stage_basis() @ b
