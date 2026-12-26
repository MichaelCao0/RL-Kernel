# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Per-sample Qwen-Image 2.1 Flow-GRPO evidence (RFC #1475, row 02).

Follow Miles 300da2ae78bf (utils/types.py and ray/data_conversion_hub/flow_grpo.py).
Capture a full trajectory with debug tensors, before training selects its SDE pairs.
The model timestep is an observation, never reconstructed from the scheduler.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, fields
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

_SCHEMA = "qwen-image-2.1-trajectory-v1"


def _check_text_length(sample, length: int) -> None:
    """Check one unpadded prompt against any length evidence retained by Miles."""
    env = getattr(sample, "denoising_env", None)
    cond = getattr(env, "pos_cond_kwargs", None)
    masks = getattr(cond, "encoder_attention_mask", None)
    if masks is not None:
        if not isinstance(masks, (list, tuple)) or len(masks) != 1:
            raise ValueError("expected one encoder_attention_mask for this sample")
        mask = masks[0]
        if not isinstance(mask, Tensor) or not (
            mask.ndim == 1 or (mask.ndim == 2 and mask.shape[0] == 1)
        ):
            raise ValueError("encoder_attention_mask must have shape [L] or [1, L]")
        if not ((mask == 0) | (mask == 1)).all() or mask.count_nonzero().item() != length:
            raise ValueError("encoder_attention_mask disagrees with unpadded text length")
    lengths = getattr(cond, "txt_seq_lens", None)
    if lengths is not None and (
        not isinstance(lengths, (list, tuple))
        or len(lengths) != 1
        or type(lengths[0]) is not int
        or lengths[0] != length
    ):
        raise ValueError("txt_seq_lens disagrees with unpadded text length")


class TrajectoryMismatch(NamedTuple):
    """The first differing field and zero-based transition, or None for metadata."""

    field: str
    step: int | None = None


@dataclass(frozen=True, eq=False, kw_only=True)
class QwenImage21Trajectory:
    """One complete, time-major record. Treat the detached CPU copies as read-only.

    For T steps, latents [T+1, tokens, 64], timesteps and sigmas [T+1] include
    the terminal state. Step i uses sigmas[i:i+2]. Model timesteps, velocities,
    noise draws and per-sample log probabilities have T entries. Miles fills
    noise and log probability with zeros outside sde_step_indices.
    """

    profile_id: str
    adapter_version: str
    text_length: int
    text_embedding_digest: str
    prefix_digest: str
    sde_step_indices: tuple[int, ...]
    latents: Tensor
    timesteps: Tensor
    model_timesteps: Tensor
    sigmas: Tensor
    rollout_model_outputs: Tensor
    rollout_variance_noises: Tensor
    rollout_log_probs: Tensor

    @classmethod
    def from_miles(
        cls,
        sample,
        *,
        profile_id: str,
        adapter_version: str,
        text_embeddings: Tensor,
        prefix_digest: str,
        model_timesteps: Tensor,
    ) -> QwenImage21Trajectory:
        """Adapt a Miles Sample without importing Miles or loading model weights.

        Supply the sample's unpadded [text_length, 4096] Qwen3-VL features, the
        lowercase SHA-256 hex digest of the observed prefix and the BF16 model
        timesteps. If Miles did not retain a mask or length, the caller must
        ensure the features contain no padding.
        Request --rollout-return-full-trajectory so step zero is the initial noise.
        """
        trajectory = sample.dit_trajectory
        debug = sample.rollout_debug_tensors
        if trajectory is None or debug is None:
            raise ValueError("Miles trajectory and rollout debug tensors are required")
        sde_steps = (sample.train_metadata or {}).get("sde_step_indices")
        if sde_steps is None:
            raise ValueError("Miles train_metadata must identify sde_step_indices")
        if trajectory.timesteps is None or trajectory.latents is None:
            raise ValueError("Miles timesteps and latents are required")
        indices = trajectory.latent_step_indices
        if indices is not None and (
            indices.dtype not in (torch.int32, torch.int64)
            or not torch.equal(indices.cpu(), torch.arange(len(trajectory.timesteps)))
        ):
            raise ValueError("expected the full latent trajectory in scheduler order")
        if not isinstance(text_embeddings, Tensor) or (
            text_embeddings.ndim != 2 or text_embeddings.shape[1] != 4096
        ):
            raise ValueError("text_embeddings must have shape [text_length, 4096]")
        _check_text_length(sample, len(text_embeddings))
        embeddings = text_embeddings.detach().cpu().contiguous()
        if not embeddings.is_floating_point() or not torch.isfinite(embeddings).all():
            raise ValueError("text_embeddings must contain finite floating-point features")
        dtype = str(embeddings.dtype).removeprefix("torch.")
        digest = hashlib.sha256(f"{dtype}|{tuple(embeddings.shape)}|contiguous|".encode())
        digest.update(embeddings.view(torch.uint8).numpy())
        return cls(
            profile_id=profile_id,
            adapter_version=adapter_version,
            text_length=len(embeddings),
            text_embedding_digest=digest.hexdigest(),
            prefix_digest=prefix_digest,
            sde_step_indices=tuple(sde_steps),
            latents=trajectory.latents,
            timesteps=trajectory.timesteps,
            model_timesteps=model_timesteps,
            sigmas=trajectory.sigmas,
            rollout_model_outputs=debug.rollout_model_outputs,
            rollout_variance_noises=debug.rollout_variance_noises,
            rollout_log_probs=sample.rollout_log_probs,
        )

    def __post_init__(self) -> None:
        for name in ("profile_id", "adapter_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        for name in ("text_embedding_digest", "prefix_digest"):
            value = getattr(self, name)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
        if type(self.text_length) is not int or self.text_length < 1:
            raise ValueError("text_length must be a positive integer")
        if not isinstance(self.latents, Tensor) or (
            self.latents.ndim != 3 or self.latents.shape[2] != 64 or not self.latents.numel()
        ):
            raise ValueError("latents must have shape [T+1, tokens, 64]")
        steps = len(self.latents) - 1
        if steps < 1:
            raise ValueError("latents must include at least one transition")
        if not isinstance(self.sde_step_indices, (tuple, list)):
            raise ValueError("sde_step_indices must be a sequence of step numbers")
        indices = tuple(self.sde_step_indices)
        if any(type(i) is not int or not 0 <= i < steps for i in indices) or indices != tuple(
            sorted(set(indices))
        ):
            raise ValueError("sde_step_indices must be increasing, unique and in range")
        object.__setattr__(self, "sde_step_indices", indices)

        grid = (steps + 1,)
        predictions = (steps, *self.latents.shape[1:])
        fp32 = (torch.float32,)
        floating = (torch.float32, torch.bfloat16)
        for name, shape, dtypes in (
            ("latents", self.latents.shape, floating),
            ("timesteps", grid, fp32),
            ("model_timesteps", (steps,), (torch.bfloat16,)),
            ("sigmas", grid, fp32),
            ("rollout_model_outputs", predictions, floating),
            # Miles uses zeros_like(model_output) on ODE steps. Any SDE draw
            # promotes the stacked noise tensor to FP32.
            ("rollout_variance_noises", predictions, fp32 if indices else floating),
            ("rollout_log_probs", (steps,), fp32),
        ):
            value = getattr(self, name)
            if not isinstance(value, Tensor) or value.shape != shape or value.dtype not in dtypes:
                raise ValueError(f"{name} must have shape {tuple(shape)} and dtype in {dtypes}")
            dtype = torch.float32 if name == "latents" else value.dtype
            snapshot = value.detach().to(
                device="cpu", dtype=dtype, copy=True, memory_format=torch.contiguous_format
            )
            if not torch.isfinite(snapshot).all():
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, snapshot)

        if not torch.equal(self.latents, self.latents.bfloat16().float()):
            raise ValueError("latents must already be rounded to BF16")
        ode = torch.ones(steps, dtype=torch.bool)
        ode[list(indices)] = False
        if self.rollout_log_probs[ode].any() or self.rollout_variance_noises[ode].any():
            raise ValueError("ODE steps must have zero noise and log probability placeholders")

    def log_prob(self, step: int) -> Tensor:
        """Read an observed SDE log probability, never an ODE placeholder."""
        if type(step) is not int or step not in self.sde_step_indices:
            raise ValueError(f"step {step} is not an SDE step")
        return self.rollout_log_probs[step]

    def save(self, path: str | Path) -> None:
        torch.save(dict(vars(self), schema=_SCHEMA), path)

    @classmethod
    def load(cls, path: str | Path) -> QwenImage21Trajectory:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict) or payload.pop("schema", None) != _SCHEMA:
            raise ValueError("unsupported Qwen-Image 2.1 trajectory schema")
        keys = {field.name for field in fields(cls)}
        if payload.keys() != keys:
            missing = keys - payload.keys()
            extra = payload.keys() - keys
            raise ValueError(f"invalid trajectory fields (missing={missing}, unexpected={extra})")
        return cls(**payload)


def compare_trajectories(
    expected: QwenImage21Trajectory, actual: QwenImage21Trajectory
) -> TrajectoryMismatch | None:
    """Compare identity, then raw bytes in denoising order.

    Within a step, check the model inputs and velocity before the scheduler
    transition (next sigma, noise, next latent and log probability).
    """
    for name in (
        "profile_id",
        "adapter_version",
        "text_length",
        "text_embedding_digest",
        "prefix_digest",
        "sde_step_indices",
    ):
        if getattr(expected, name) != getattr(actual, name):
            return TrajectoryMismatch(name)
    if expected.latents.shape != actual.latents.shape:
        return TrajectoryMismatch("latents")

    def differs(name: str, index: int) -> bool:
        left = getattr(expected, name)[index]
        right = getattr(actual, name)[index]
        return left.dtype != right.dtype or not torch.equal(
            left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)
        )

    if differs("latents", 0):
        return TrajectoryMismatch("latents")
    for step in range(len(expected.model_timesteps)):
        for name in ("timesteps", "model_timesteps", "sigmas", "rollout_model_outputs"):
            if differs(name, step):
                return TrajectoryMismatch(name, step)
        if differs("sigmas", step + 1):
            return TrajectoryMismatch("sigmas", step)
        if differs("rollout_variance_noises", step):
            return TrajectoryMismatch("rollout_variance_noises", step)
        if differs("latents", step + 1):
            return TrajectoryMismatch("latents", step)
        if differs("rollout_log_probs", step):
            return TrajectoryMismatch("rollout_log_probs", step)
    if differs("timesteps", -1):
        return TrajectoryMismatch("timesteps", len(expected.model_timesteps))
    return None
