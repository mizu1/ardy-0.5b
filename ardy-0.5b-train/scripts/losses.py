"""Stage 1 distillation losses: cosine + log-norm match + in-batch relational KD."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cosine_loss(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return 1.0 - F.cosine_similarity(z, t, dim=-1).mean()


def norm_loss(z: torch.Tensor, t: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.mse_loss(
        torch.log(z.norm(dim=-1) + eps), torch.log(t.norm(dim=-1) + eps)
    )


def relational_loss(z: torch.Tensor, t: torch.Tensor, tau: float = 0.05) -> torch.Tensor:
    z = F.normalize(z.float(), dim=-1)
    t = F.normalize(t.float(), dim=-1)
    log_q = F.log_softmax(z @ z.T / tau, dim=-1)
    log_p = F.log_softmax(t @ t.T / tau, dim=-1)
    forward = F.kl_div(log_q, log_p.exp(), reduction="batchmean")
    backward = F.kl_div(log_p, log_q.exp(), reduction="batchmean")
    return 0.5 * (forward + backward)


def distillation_loss(
    z: torch.Tensor,
    t: torch.Tensor,
    warmup: float = 1.0,
    tau: float = 0.05,
    w_norm: float = 0.1,
    w_rkd: float = 0.5,
) -> tuple[torch.Tensor, dict]:
    cos = cosine_loss(z, t)
    nrm = norm_loss(z, t)
    rkd = relational_loss(z, t, tau=tau)
    total = cos + warmup * (w_norm * nrm + w_rkd * rkd)
    return total, {
        "loss": float(total.detach()),
        "cos": float((1.0 - cos).detach()),
        "norm": float(nrm.detach()),
        "rkd": float(rkd.detach()),
    }
