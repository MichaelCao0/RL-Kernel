# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU evidence for RFC #1475 row 02, using the Miles per-sample layout."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.models.qwen_image_21.trajectory import (
    QwenImage21Trajectory,
    TrajectoryMismatch,
    compare_trajectories,
)


@pytest.fixture
def sample():
    # Four transitions, including an ODE step on either side of the SDE window.
    latents = torch.arange(5 * 4 * 64).reshape(5, 4, 64).bfloat16()
    noises = torch.zeros(4, 4, 64)
    noises[1:3] = 0.25
    return SimpleNamespace(
        dit_trajectory=SimpleNamespace(
            latents=latents,
            latent_step_indices=torch.arange(5),
            timesteps=torch.tensor([1000.0, 766.624, 500.0, 250.0, 20.0]),
            sigmas=torch.tensor([1.0, 0.766624, 0.5, 0.25, 0.02]),
        ),
        rollout_debug_tensors=SimpleNamespace(
            rollout_variance_noises=noises,
            rollout_model_outputs=torch.ones_like(noises).transpose(0, 1),
        ),
        rollout_log_probs=torch.tensor([0.0, -0.75, -0.5, 0.0]),
        train_metadata={"sde_step_indices": [1, 2]},
    )


def capture(sample, length=3):
    times = sample.dit_trajectory.timesteps[:-1]
    return QwenImage21Trajectory.from_miles(
        sample,
        profile_id="qi21-recipe",
        adapter_version="lora-8",
        text_embeddings=torch.ones(length, 4096, dtype=torch.bfloat16),
        prefix_digest="ab" * 32,
        model_timesteps=times.bfloat16() / 1000,
    )


def test_round_trip_and_snapshot(tmp_path, sample):
    record = capture(sample)
    path = tmp_path / "sample.pt"
    record.save(path)
    loaded = QwenImage21Trajectory.load(path)
    assert compare_trajectories(record, loaded) is None
    assert loaded.latents.dtype == torch.float32
    assert torch.equal(loaded.latents, sample.dit_trajectory.latents.float())
    assert loaded.model_timesteps.dtype == torch.bfloat16
    assert loaded.model_timesteps[1] != (loaded.timesteps[1] / 1000).bfloat16()
    assert loaded.sigmas[1:3].tolist() == pytest.approx([0.766624, 0.5])
    assert loaded.log_prob(1).item() == -0.75
    with pytest.raises(ValueError, match="not an SDE"):
        loaded.log_prob(0)

    sample.dit_trajectory.latents.zero_()
    sample.rollout_debug_tensors.rollout_model_outputs.zero_()
    sample.rollout_log_probs.zero_()
    assert compare_trajectories(record, loaded) is None


def test_identity_before_tensor_comparison(sample):
    original = capture(sample)
    padded = capture(sample, length=5)
    assert compare_trajectories(original, padded) == TrajectoryMismatch("text_length")
    stale = replace(padded, adapter_version="lora-7")
    assert compare_trajectories(original, stale) == TrajectoryMismatch("adapter_version")
    other = replace(stale, profile_id="other")
    assert compare_trajectories(original, other) == TrajectoryMismatch("profile_id")


@pytest.mark.parametrize("field", ["text_embedding_digest", "prefix_digest"])
def test_conditioning_mismatch(sample, field):
    original = capture(sample)
    other = replace(original, **{field: "00" * 32})
    assert compare_trajectories(original, other) == TrajectoryMismatch(field)


@pytest.mark.parametrize(
    "field,index,first_step",
    [
        ("latents", 0, None),
        ("latents", 3, 2),
        ("timesteps", 1, 1),
        ("timesteps", 4, 4),
        ("model_timesteps", 1, 1),
        ("sigmas", 2, 1),  # next_sigma of transition 1
        ("rollout_model_outputs", 2, 2),
        ("rollout_variance_noises", 1, 1),
        ("rollout_log_probs", 2, 2),
    ],
)
def test_first_difference_in_execution_order(sample, field, index, first_step):
    expected = capture(sample)
    actual = capture(sample)
    getattr(actual, field)[index].neg_()
    if index < 4:
        actual.timesteps[-1] += 1
    assert compare_trajectories(expected, actual) == TrajectoryMismatch(field, first_step)


def test_same_value_different_bits(sample):
    a = capture(sample)
    b = capture(sample)
    b.latents[0, 0, 0] = -0.0
    assert torch.equal(a.latents, b.latents)
    assert compare_trajectories(a, b) == TrajectoryMismatch("latents")


@pytest.mark.parametrize(
    "field,value",
    [
        ("latents", torch.full((5, 4, 64), 0.1)),
        ("sigmas", torch.ones(4)),
        ("model_timesteps", torch.ones(4)),
        ("rollout_log_probs", torch.tensor([0.0, torch.nan, 0.0, 0.0])),
        ("rollout_model_outputs", torch.ones(3, 4, 64)),
        ("rollout_variance_noises", torch.ones(4, 4, 64)),
        ("rollout_variance_noises", torch.zeros(4, 4, 64, dtype=torch.bfloat16)),
        ("sde_step_indices", (2, 1)),
        ("sde_step_indices", (1, 4)),
        ("text_length", 0),
    ],
)
def test_malformed_record(sample, field, value):
    with pytest.raises(ValueError):
        replace(capture(sample), **{field: value})


def test_reject_partial_trajectory(sample):
    sample.dit_trajectory.latent_step_indices = torch.tensor([1, 2, 3])
    with pytest.raises(ValueError, match="full latent trajectory"):
        capture(sample)


def test_missing_window_is_not_inferred_from_nonzero_values(sample):
    sample.train_metadata = None
    with pytest.raises(ValueError, match="sde_step_indices"):
        capture(sample)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_full_ode_trajectory_has_no_log_probability(sample, dtype):
    sample.train_metadata["sde_step_indices"] = []
    sample.dit_trajectory.latent_step_indices = None
    debug = sample.rollout_debug_tensors
    debug.rollout_model_outputs = debug.rollout_model_outputs.to(dtype)
    debug.rollout_variance_noises = torch.zeros_like(debug.rollout_model_outputs)
    sample.rollout_log_probs.zero_()
    record = capture(sample)
    assert record.rollout_variance_noises.dtype == dtype
    with pytest.raises(ValueError, match="not an SDE"):
        record.log_prob(1)


def test_reject_unknown_schema(tmp_path):
    path = tmp_path / "other.pt"
    torch.save({"schema": "other"}, path)
    with pytest.raises(ValueError, match="schema"):
        QwenImage21Trajectory.load(path)


def test_miles_mask_checks_actual_length_before_hashing(sample):
    # The same five rows may include two padding positions in one rollout.
    cond = SimpleNamespace(encoder_attention_mask=[torch.tensor([[1, 1, 1, 0, 0]])])
    sample.denoising_env = SimpleNamespace(pos_cond_kwargs=cond)
    short = capture(sample, length=3)
    with pytest.raises(ValueError, match="encoder_attention_mask"):
        capture(sample, length=5)
    cond.encoder_attention_mask = [torch.ones(5, dtype=torch.bool)]
    full = capture(sample, length=5)
    assert compare_trajectories(short, full) == TrajectoryMismatch("text_length")


@pytest.mark.parametrize("mask", [torch.ones(2, 3), torch.tensor([1, 1, 2]), torch.tensor(3)])
def test_reject_malformed_text_mask(sample, mask):
    cond = SimpleNamespace(encoder_attention_mask=[mask])
    sample.denoising_env = SimpleNamespace(pos_cond_kwargs=cond)
    with pytest.raises(ValueError, match="encoder_attention_mask"):
        capture(sample)


def test_miles_length_metadata_must_agree_with_unpadded_embeddings(sample):
    cond = SimpleNamespace(txt_seq_lens=[3])
    sample.denoising_env = SimpleNamespace(pos_cond_kwargs=cond)
    assert capture(sample).text_length == 3
    with pytest.raises(ValueError, match="txt_seq_lens"):
        capture(sample, length=4)


def test_same_step_reports_model_output_before_scheduler_transition(sample):
    expected = capture(sample)
    actual = capture(sample)
    actual.rollout_model_outputs[1].neg_()
    actual.sigmas[2] += 0.1
    assert compare_trajectories(expected, actual) == TrajectoryMismatch("rollout_model_outputs", 1)


@pytest.mark.parametrize(
    "key,value",
    [
        ("latents", None),
        ("sde_step_indices", None),
        ("prefix_digest", "invalid"),
        ("text_embedding_digest", "z" * 64),
        ("text_length", False),
    ],
)
def test_reject_invalid_saved_field(sample, tmp_path, key, value):
    path = tmp_path / "broken.pt"
    capture(sample).save(path)
    payload = torch.load(path, weights_only=True)
    payload[key] = value
    torch.save(payload, path)
    with pytest.raises(ValueError, match=key):
        QwenImage21Trajectory.load(path)


def test_reject_missing_field(sample, tmp_path):
    path = tmp_path / "partial.pt"
    capture(sample).save(path)
    payload = torch.load(path, weights_only=True)
    del payload["sigmas"]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="sigmas"):
        QwenImage21Trajectory.load(path)
