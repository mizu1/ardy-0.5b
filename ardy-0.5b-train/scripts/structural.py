"""Structural distillation losses: attention CKA (IRA) and Sinkhorn OT (OTIS)."""

from __future__ import annotations

import torch


def cka_linear(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    numerator = (y.T @ x).pow(2).sum()
    denominator = (x.T @ x).norm() * (y.T @ y).norm()
    return numerator / denominator.clamp_min(1e-8)


def attention_cka(
    teacher_attention: torch.Tensor,
    student_attention: torch.Tensor,
    idx_teacher: torch.Tensor,
    idx_student: torch.Tensor,
) -> torch.Tensor:
    teacher = teacher_attention.mean(dim=0).index_select(0, idx_teacher).index_select(1, idx_teacher)
    student = student_attention.mean(dim=0).index_select(0, idx_student).index_select(1, idx_student)
    return cka_linear(teacher, student)


def sinkhorn(cost: torch.Tensor, mass_t: torch.Tensor, mass_s: torch.Tensor, eps: float = 0.05, iters: int = 50):
    kernel = torch.exp(-cost / eps).clamp_min(1e-12)
    u = torch.ones_like(mass_t)
    v = torch.ones_like(mass_s)
    for _ in range(iters):
        u = mass_t / (kernel @ v).clamp_min(1e-12)
        v = mass_s / (kernel.T @ u).clamp_min(1e-12)
    transport = u[:, None] * kernel * v[None, :]
    return (transport * cost).sum()


def otis_loss(
    teacher_hidden: torch.Tensor,
    student_hidden_projected: torch.Tensor,
    mass_t: torch.Tensor,
    eps: float = 0.05,
) -> torch.Tensor:
    t = torch.nn.functional.normalize(teacher_hidden.float(), dim=-1)
    s = torch.nn.functional.normalize(student_hidden_projected.float(), dim=-1)
    cost = (1.0 - t @ s.T).float()
    mass = mass_t.float().clamp_min(1e-8)
    mass = mass / mass.sum()
    mass_s = torch.full_like(mass, 1.0 / mass.numel())
    return sinkhorn(cost, mass, mass_s, eps=eps)
