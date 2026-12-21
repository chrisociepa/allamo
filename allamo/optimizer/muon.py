"""Muon for hidden-layer matrices combined with AdamW for all remaining parameters.

torch.optim.Muon only handles plain 2D tensors. The Muon subclass below keeps PyTorch's
implementation for them and adds DTensor support (FSDP2 and tensor parallelism):
the update is gathered, orthogonalized as a whole matrix and sharded back.

MuonWithAuxAdamW presents Muon and AdamW as a single torch.optim.Optimizer. GradScaler,
learning rate updates and checkpointing (torch.save as well as DCP) therefore see one
optimizer with one state_dict, laid out like any other PyTorch optimizer.
"""
import math
from collections.abc import Iterable
from typing import Any

import torch
from torch.distributed.tensor import DTensor, distribute_tensor
from torch.optim._muon import _adjust_lr, _zeropower_via_newtonschulz


def _orthogonalize(update: torch.Tensor, group: dict) -> torch.Tensor:
    def newton_schulz(matrix):
        result = _zeropower_via_newtonschulz(matrix, group["ns_coefficients"], group["ns_steps"], group["eps"])
        # Muon+ (arXiv:2602.21545, Algorithm 1). Normalize before re-sharding.
        # Accumulate norms in FP32 without materializing a full FP32 matrix.
        direction = group.get("muon_plus_normalization")
        if direction:
            preserve = group.get("muon_plus_preserve_norm", False)
            if preserve:
                before = torch.linalg.vector_norm(result, dtype=torch.float32)
            for axis in direction.split("_"):
                dim = {"col": 0, "row": 1}[axis]
                norms = torch.linalg.vector_norm(result, dim=dim, keepdim=True, dtype=torch.float32)
                result.mul_(norms.square_().add_(1e-8).rsqrt_())
            if preserve:
                # Match the measured norm even for approximate polar factors and zero rows.
                after = torch.linalg.vector_norm(result, dtype=torch.float32)
                result.mul_(before / after.clamp_min_(1e-30))
        return result

    if not isinstance(update, DTensor):
        return newton_schulz(update)
    # Newton-Schulz needs the whole matrix. Every rank computes the same result
    # and keeps only its own shard, so no scatter is needed afterwards.
    full = newton_schulz(update.full_tensor()).to(update.dtype)
    return distribute_tensor(full, update.device_mesh, update.placements, src_data_rank=None)


class Muon(torch.optim.Muon):
    """Extend torch.optim.Muon with DTensor support and optional Muon+ normalization."""

    @torch.no_grad()
    def step(self, closure=None):
        # PyTorch's dense step also passes BF16 momentum directly to Newton-Schulz
        # without Nesterov. Use our protected path for that case in plain Muon too.
        if not any(
            g.get("muon_plus_normalization") or g.get("muon_lr_scaling") == "paper"
            or any(isinstance(p, DTensor) or (not g["nesterov"] and p.dtype == torch.bfloat16)
                   for p in g["params"])
            for g in self.param_groups
        ):
            return super().step(closure)

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        # Mirrors torch.optim._muon._single_tensor_muon
        for group in self.param_groups:
            lr = float(group["lr"])
            weight_decay = group["weight_decay"]
            momentum = group["momentum"]
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise ValueError("Param gradient must be a 2D matrix")
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad, memory_format=torch.preserve_format)
                buf = state["momentum_buffer"]
                buf.lerp_(grad, 1 - momentum)
                update = grad.lerp(buf, momentum) if group["nesterov"] else buf
                # Newton-Schulz normalizes in place after .bfloat16(), which can alias buf.
                if update is buf and buf.dtype == torch.bfloat16:
                    update = buf.clone()
                update = _orthogonalize(update, group)
                if group.get("muon_lr_scaling") == "paper":
                    # Unlike PyTorch's "original", the paper also scales down wide matrices.
                    adjusted_lr = lr * math.sqrt(param.size(0) / param.size(1))
                else:
                    adjusted_lr = _adjust_lr(lr, group["adjust_lr_fn"], param.shape)
                param.mul_(1 - lr * weight_decay)
                param.add_(update, alpha=-adjusted_lr)
        return loss


class MuonWithAuxAdamW(torch.optim.Optimizer):
    """Muon for param groups marked with ``use_muon=True``, AdamW for the others.

    The inner optimizers share param group dicts and the state dict with this wrapper,
    so ``param_groups``, ``state``, ``state_dict()`` and ``load_state_dict()`` work
    as for a single optimizer.
    """

    def __init__(
        self,
        param_groups: Iterable[dict[str, Any]],
        muon_kwargs: dict[str, Any] | None = None,
        adamw_kwargs: dict[str, Any] | None = None,
    ):
        groups = [dict(group, use_muon=bool(group.get("use_muon", False))) for group in param_groups]
        super().__init__(groups, defaults={})
        muon_groups, adamw_groups = self._split_groups()
        self._muon = Muon(muon_groups, **(muon_kwargs or {})) if muon_groups else None
        self._adamw = torch.optim.AdamW(adamw_groups, **(adamw_kwargs or {})) if adamw_groups else None
        # Copy the defaults filled in by the inner optimizers into the shared group dicts
        for child, child_groups in self._children(muon_groups, adamw_groups):
            for shared, own in zip(child_groups, child.param_groups):
                for key, value in own.items():
                    shared.setdefault(key, value)
        self._bind_children()

    def _split_groups(self):
        muon_groups = [g for g in self.param_groups if g["use_muon"]]
        adamw_groups = [g for g in self.param_groups if not g["use_muon"]]
        return muon_groups, adamw_groups

    def _children(self, muon_groups, adamw_groups):
        return [(c, g) for c, g in ((self._muon, muon_groups), (self._adamw, adamw_groups)) if c is not None]

    def _bind_children(self):
        for child, groups in self._children(*self._split_groups()):
            child.param_groups = groups
            child.state = self.state

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for child, _ in self._children(*self._split_groups()):
            child.step()
        return loss

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved_flags = [bool(g.get("use_muon", False)) for g in state_dict["param_groups"]]
        current_flags = [g["use_muon"] for g in self.param_groups]
        if saved_flags != current_flags:
            raise ValueError(
                f"Optimizer state has a different Muon/AdamW group layout "
                f"(saved use_muon={saved_flags}, current use_muon={current_flags})"
            )
        # Restore buffers and the scheduled LR, but use the current Muon configuration.
        # Replacing the whole group also removes Muon+ flags when switching back to Muon.
        groups = [
            dict(current, params=saved["params"], lr=saved["lr"]) if current["use_muon"] else saved
            for current, saved in zip(self.param_groups, state_dict["param_groups"])
        ]
        super().load_state_dict(dict(state_dict, param_groups=groups))
        # Optimizer.load_state_dict creates new group dicts and a new state dict
        self._bind_children()
