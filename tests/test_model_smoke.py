"""End-to-end smoke tests for the BlueMagpie hybrid on tiny configs.

Exercises the full graph: Barbet TSLM -> projection adapter -> FSQ -> RALM ->
LocDiT diffusion loss (training), and the cached AR generation loop
(inference) — without any pretrained weights or audio files. Full forward
smokes require CUDA because the current Barbet/Mamba RMSNorm path uses Triton
kernels.
"""

import math

import pytest
import torch
from tiny_models import StubVAE, tiny_config

from bluemagpie import BlueMagpieModel, set_training_stage
from bluemagpie.duration_prior import DurationPriorBounds, DurationStopPolicy
from bluemagpie.model import (
    _duration_guided_stop_update,
    _generation_retry_limits,
    _generation_stop_update,
    _remaining_guided_stop_probability,
    _stop_hysteresis_update,
)


@pytest.fixture(scope="module")
def model() -> BlueMagpieModel:
    torch.manual_seed(0)
    return BlueMagpieModel(tiny_config(), tokenizer=None, audio_vae=None, device="cpu")


class _TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        table = {
            "hello world": [10, 11, 12],
            "centroid text": [13, 14, 15],
            "punct text!": [16, 17, 18],
        }
        return table[text]


def _generation_model() -> BlueMagpieModel:
    cfg = tiny_config()
    vae = StubVAE(latent_dim=cfg.feat_dim)
    model = BlueMagpieModel(cfg, tokenizer=_TinyTokenizer(), audio_vae=vae, device="cpu")
    model.audio_vae.decode = lambda latent: torch.zeros(1, 1, 160, dtype=torch.float32)
    return model


def test_special_tokens_appended_after_barbet_vocab(model):
    # no padded region declared -> append-and-grow behaviour (5 special tokens)
    assert model.audio_start_token == 64
    assert model.ref_audio_end_token == 67
    assert model.spk_token == 68
    assert model.barbet_config.vocab_size == 69
    assert model.base_lm.embed_tokens.num_embeddings == 69


def test_generate_reference_wav_builds_ref_prefix_without_reference_text(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_encode_wav(path, padding_mode="right"):
        assert path == "speaker.wav"
        assert padding_mode == "right"
        return torch.ones(2, model.patch_size, model.feat_dim)

    def fake_inference(text, text_mask, feat, feat_mask, **kwargs):
        captured["text"] = text.detach().cpu()
        captured["text_mask"] = text_mask.detach().cpu()
        captured["feat_mask"] = feat_mask.detach().cpu()
        captured["spk_mask"] = kwargs["spk_mask"].detach().cpu()
        yield torch.zeros(1, model.feat_dim, model.patch_size), torch.zeros(2, model.patch_size, model.feat_dim), 0

    monkeypatch.setattr(model, "_encode_wav", fake_encode_wav)
    monkeypatch.setattr(model, "_inference", fake_inference)

    audio = model.generate(target_text="hello world", reference_wav_path="speaker.wav", inference_timesteps=1)

    expected = [
        model.spk_token,
        model.ref_audio_start_token,
        0,
        0,
        model.ref_audio_end_token,
        10,
        11,
        12,
        model.audio_start_token,
    ]
    assert audio.shape == (1, 160)
    assert captured["text"][0].tolist() == expected
    assert captured["text_mask"][0].to(torch.int32).tolist() == [1, 1, 0, 0, 1, 1, 1, 1, 1]
    assert captured["feat_mask"][0].to(torch.int32).tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 0]
    assert captured["spk_mask"][0].sum().item() == 0


def test_generate_centroid_mode_keeps_target_text_and_speaker_slot(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_inference(text, text_mask, feat, feat_mask, **kwargs):
        del text_mask, feat, feat_mask
        captured["text"] = text.detach().cpu()
        captured["speaker_centroids"] = kwargs["speaker_centroids"].detach().cpu()
        captured["spk_mask"] = kwargs["spk_mask"].detach().cpu()
        yield torch.zeros(1, model.feat_dim, model.patch_size), torch.zeros(1, model.patch_size, model.feat_dim), 0

    monkeypatch.setattr(model, "_inference", fake_inference)

    centroid = torch.arange(model.speaker_embed_dim, dtype=torch.float32)
    model.generate(target_text="centroid text", speaker_centroid=centroid, inference_timesteps=1)

    assert captured["text"][0].tolist() == [model.spk_token, 13, 14, 15, model.audio_start_token]
    assert captured["spk_mask"][0].to(torch.int32).tolist() == [1, 0, 0, 0, 0]
    torch.testing.assert_close(captured["speaker_centroids"], centroid.reshape(1, -1))


def test_generate_normalizes_target_before_tokenization(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_inference(text, text_mask, feat, feat_mask, **kwargs):
        del text_mask, feat, feat_mask, kwargs
        captured["text"] = text.detach().cpu()
        yield torch.zeros(1, model.feat_dim, model.patch_size), torch.zeros(1, model.patch_size, model.feat_dim), 0

    monkeypatch.setattr(model, "_inference", fake_inference)

    model.generate(target_text="punct text!!!", inference_timesteps=1)

    assert captured["text"][0].tolist() == [model.spk_token, 16, 17, 18, model.audio_start_token]


def test_generation_retry_limits_preserve_raised_min_len():
    generation_max_len, retry_threshold_steps = _generation_retry_limits(
        target_text_length=40,
        min_len=75,
        max_len=2000,
        retry_badcase_ratio_threshold=1.25,
    )

    assert generation_max_len == 2000
    assert retry_threshold_steps == 77


def test_generation_retry_limits_keep_detector_separate_from_generation_cap():
    generation_max_len, retry_threshold_steps = _generation_retry_limits(
        target_text_length=40,
        min_len=2,
        max_len=2000,
        retry_badcase_ratio_threshold=1.25,
    )

    assert generation_max_len == 2000
    assert retry_threshold_steps == 50


def test_stop_hysteresis_requires_consecutive_threshold_hits():
    hits, stop = _stop_hysteresis_update(
        0.70,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=0,
        eligible=True,
    )
    assert (hits, stop) == (1, False)
    hits, stop = _stop_hysteresis_update(
        0.60,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=hits,
        eligible=True,
    )
    assert (hits, stop) == (0, False)
    hits, stop = _stop_hysteresis_update(
        0.80,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=0,
        eligible=True,
    )
    hits, stop = _stop_hysteresis_update(
        0.75,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=hits,
        eligible=True,
    )
    assert (hits, stop) == (2, True)


def test_forced_length_ignores_stop_hysteresis_until_exact_step():
    hits, stop, reason = _generation_stop_update(
        0.99,
        threshold=0.65,
        consecutive_required=1,
        consecutive_hits=0,
        eligible=True,
        generated_steps=3,
        force_length_steps=4,
    )
    assert (hits, stop, reason) == (0, False, None)

    hits, stop, reason = _generation_stop_update(
        0.99,
        threshold=0.65,
        consecutive_required=1,
        consecutive_hits=hits,
        eligible=True,
        generated_steps=4,
        force_length_steps=4,
    )
    assert (hits, stop, reason) == (0, True, "forced_length")


def test_duration_guidance_blocks_stop_until_lower_bound_then_uses_hysteresis():
    policy = DurationStopPolicy(
        mode="quantile",
        bounds=DurationPriorBounds(4, 5, 6, 8, 10, "q05", "q99"),
        hazard_strength=0.0,
        force_upper=False,
    )
    hits, stop, reason, decision = _duration_guided_stop_update(
        0.99,
        policy=policy,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=0,
        eligible=True,
        generated_steps=4,
    )
    assert (hits, stop, reason, decision.block_stop) == (0, False, None, True)

    hits, stop, reason, _ = _duration_guided_stop_update(
        0.99,
        policy=policy,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=hits,
        eligible=True,
        generated_steps=5,
    )
    assert (hits, stop, reason) == (1, False, None)
    hits, stop, reason, _ = _duration_guided_stop_update(
        0.99,
        policy=policy,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=hits,
        eligible=True,
        generated_steps=6,
    )
    assert (hits, stop, reason) == (2, True, "stop_hysteresis")


def test_duration_guidance_can_force_upper_bound_without_changing_user_max_len(monkeypatch):
    policy = DurationStopPolicy(
        mode="quantile",
        bounds=DurationPriorBounds(4, 5, 6, 8, 10, "q05", "q99"),
        hazard_strength=0.0,
        force_upper=True,
    )
    hits, stop, reason, _ = _duration_guided_stop_update(
        0.01,
        policy=policy,
        threshold=0.65,
        consecutive_required=2,
        consecutive_hits=0,
        eligible=True,
        generated_steps=10,
    )
    assert (hits, stop, reason) == (0, True, "duration_upper_bound")

    model = _generation_model()
    captured = {}

    def fake_inference(*args, **kwargs):
        del args
        captured.update(kwargs)
        yield (
            torch.zeros(1, model.feat_dim, model.patch_size),
            torch.zeros(1, model.patch_size, model.feat_dim),
            0,
        )

    monkeypatch.setattr(model, "_inference", fake_inference)
    model.generate(
        target_text="hello world",
        max_len=321,
        duration_stop_guidance="constant",
    )
    assert captured["max_len"] == 321
    assert captured["duration_stop_policy"].enabled


def test_duration_head_guidance_is_deferred_until_prefill(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_inference(*args, **kwargs):
        del args
        captured.update(kwargs)
        yield (
            torch.zeros(1, model.feat_dim, model.patch_size),
            torch.zeros(1, model.patch_size, model.feat_dim),
            0,
        )

    monkeypatch.setattr(model, "_inference", fake_inference)
    model.generate(
        target_text="hello world",
        duration_stop_guidance="head",
        duration_head_lower_ratio=0.85,
        duration_head_upper_ratio=1.35,
    )
    assert captured["duration_stop_policy"] is None
    assert captured["use_duration_head_stop"] is True
    assert captured["duration_head_lower_ratio"] == pytest.approx(0.85)
    assert captured["duration_head_upper_ratio"] == pytest.approx(1.35)


def test_remaining_guidance_is_forwarded_to_inference(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_inference(*args, **kwargs):
        del args
        captured.update(kwargs)
        yield (
            torch.zeros(1, model.feat_dim, model.patch_size),
            torch.zeros(1, model.patch_size, model.feat_dim),
            0,
        )

    monkeypatch.setattr(model, "_inference", fake_inference)
    model.generate(
        target_text="hello world",
        remaining_guidance_strength=0.75,
        remaining_stop_threshold=1.25,
    )

    assert captured["remaining_guidance_strength"] == pytest.approx(0.75)
    assert captured["remaining_stop_threshold"] == pytest.approx(1.25)


def test_duration_guidance_off_is_equivalent_and_force_length_bypasses_prior(monkeypatch, tmp_path):
    model = _generation_model()
    captured_policies = []

    def fake_inference(*args, **kwargs):
        del args
        captured_policies.append(kwargs["duration_stop_policy"])
        steps = int(kwargs.get("force_length_steps") or 1)
        yield (
            torch.zeros(1, model.feat_dim, model.patch_size * steps),
            torch.zeros(steps, model.patch_size, model.feat_dim),
            0,
        )

    monkeypatch.setattr(model, "_inference", fake_inference)
    implicit_off = model.generate(target_text="hello world")
    explicit_off = model.generate(target_text="hello world", duration_stop_guidance="off")
    torch.testing.assert_close(implicit_off, explicit_off, rtol=0, atol=0)

    missing_prior = tmp_path / "must-not-be-loaded.json"
    forced = model.generate(
        target_text="hello world",
        force_length_steps=3,
        duration_stop_guidance="quantile",
        duration_prior_path=str(missing_prior),
    )
    assert forced.shape == implicit_off.shape
    assert captured_policies == [None, None, None]


def test_generate_return_info_is_opt_in_and_backward_compatible(monkeypatch):
    model = _generation_model()
    captured = {}

    def fake_inference(*args, return_info=False, **kwargs):
        del args
        captured["duration_speech_units"] = kwargs["duration_speech_units"]
        base = (
            torch.zeros(1, model.feat_dim, model.patch_size),
            torch.zeros(3, model.patch_size, model.feat_dim),
            0,
        )
        if return_info:
            yield (*base, {"generated_steps": 3, "context_len": 0, "stop_step": 3})
        else:
            yield base

    monkeypatch.setattr(model, "_inference", fake_inference)
    audio = model.generate(target_text="hello world")
    assert isinstance(audio, torch.Tensor)

    audio_with_info, info = model.generate(target_text="hello world", return_info=True)
    assert isinstance(audio_with_info, torch.Tensor)
    assert info["generated_steps"] == 3
    assert info["target_text_length"] == 3
    assert info["selected_retry_candidate_length"] == 3
    assert captured["duration_speech_units"] == 4


def test_generation_seed_uses_fresh_request_local_noise_generator(monkeypatch):
    model = _generation_model()
    draws = []

    def fake_inference(*args, noise_generator=None, **kwargs):
        del args, kwargs
        draws.append(torch.randn(8, generator=noise_generator))
        yield (
            torch.zeros(1, model.feat_dim, model.patch_size),
            torch.zeros(1, model.patch_size, model.feat_dim),
            0,
        )

    monkeypatch.setattr(model, "_inference", fake_inference)
    model.generate(target_text="hello world", generation_seed=123)
    torch.randn(32)
    model.generate(target_text="hello world", generation_seed=123)

    torch.testing.assert_close(draws[0], draws[1], rtol=0, atol=0)


def test_ref_audio_mean_bottleneck_only_collapses_reference_span():
    model = _generation_model()
    model.config.ref_audio_bottleneck = "mean"
    H_tslm = model.barbet_config.hidden_size
    H_lm = model.config.vox_lm_config.hidden_size

    text = torch.tensor(
        [
            [
                model.ref_audio_start_token,
                0,
                0,
                model.ref_audio_end_token,
                10,
                model.audio_start_token,
                0,
            ]
        ],
        dtype=torch.long,
    )
    audio_mask = torch.tensor([[0, 1, 1, 0, 0, 0, 1]], dtype=torch.float32)
    feat_embed_tslm = torch.arange(text.numel() * H_tslm, dtype=torch.float32).reshape(1, text.numel(), H_tslm)
    feat_embed_lm = torch.arange(text.numel() * H_lm, dtype=torch.float32).reshape(1, text.numel(), H_lm)

    out_tslm, out_lm = model._apply_ref_audio_bottleneck(text, audio_mask, feat_embed_tslm, feat_embed_lm)

    torch.testing.assert_close(out_tslm[:, 1, :], out_tslm[:, 2, :])
    torch.testing.assert_close(out_lm[:, 1, :], out_lm[:, 2, :])
    torch.testing.assert_close(out_tslm[:, 1, :], feat_embed_tslm[:, 1:3, :].mean(dim=1))
    torch.testing.assert_close(out_lm[:, 1, :], feat_embed_lm[:, 1:3, :].mean(dim=1))
    torch.testing.assert_close(out_tslm[:, 6, :], feat_embed_tslm[:, 6, :])
    torch.testing.assert_close(out_lm[:, 6, :], feat_embed_lm[:, 6, :])


def test_fixed_k_reference_prefix_has_duration_independent_layout():
    model = _generation_model()
    model.config.ref_audio_bottleneck = "fixed_k_latent"
    model.config.ref_audio_summary_tokens = 4
    layouts = []
    for ref_length in (3, 11):
        ref = torch.arange(
            ref_length * model.patch_size * model.feat_dim,
            dtype=torch.float32,
        ).reshape(ref_length, model.patch_size, model.feat_dim)
        tokens, feats, text_mask, audio_mask = model._make_ref_prefix(ref, torch.device("cpu"))
        layouts.append((tokens, text_mask, audio_mask))
        assert feats.shape[0] == 6

    for tokens, text_mask, audio_mask in layouts:
        assert tokens.shape[0] == 6
        assert audio_mask.tolist() == [0, 1, 1, 1, 1, 0]
        assert text_mask.tolist() == [1, 0, 0, 0, 0, 1]
    torch.testing.assert_close(layouts[0][0], layouts[1][0])


def test_speaker_step_injection_zero_gate_preserves_hidden(model):
    centroids = torch.randn(2, model.speaker_embed_dim)
    spk_mask = torch.tensor([[1, 0], [1, 0]], dtype=torch.float32)
    hidden = torch.randn(2, 3, model.config.vox_lm_config.hidden_size)

    vox_bias, dit_bias = model._speaker_step_biases(centroids, spk_mask, dtype=hidden.dtype)
    torch.testing.assert_close(vox_bias, torch.zeros_like(vox_bias))
    torch.testing.assert_close(dit_bias, torch.zeros_like(dit_bias))
    torch.testing.assert_close(model._add_step_bias(hidden, vox_bias), hidden)

    with torch.no_grad():
        model.spk_vox_gate.fill_(1.0)
    nonzero_bias, _ = model._speaker_step_biases(centroids, spk_mask, dtype=hidden.dtype)
    assert not torch.equal(model._add_step_bias(hidden, nonzero_bias), hidden)
    with torch.no_grad():
        model.spk_vox_gate.zero_()


def test_speaker_residual_injection_is_zero_gated_and_acoustic_only(model):
    centroids = torch.randn(2, model.speaker_embed_dim)
    spk_mask = torch.tensor([[1, 0], [1, 0]], dtype=torch.float32)
    residual = torch.randn(2, 3, model.config.vox_lm_config.hidden_size)

    bias = model._speaker_residual_bias(centroids, spk_mask, dtype=residual.dtype)
    torch.testing.assert_close(bias, torch.zeros_like(bias))
    torch.testing.assert_close(model._add_step_bias(residual, bias), residual)
    with torch.no_grad():
        model.spk_res_gate.fill_(1.0)
    bias = model._speaker_residual_bias(centroids, spk_mask, dtype=residual.dtype)
    assert not torch.equal(model._add_step_bias(residual, bias), residual)
    with torch.no_grad():
        model.spk_res_gate.zero_()


def test_speaker_step_injection_all_dropped_keeps_gradient_path(model):
    centroids = torch.randn(2, model.speaker_embed_dim)
    spk_mask = torch.zeros(2, 2, dtype=torch.float32)

    _, dit_bias = model._speaker_step_biases(centroids, spk_mask, dtype=torch.float32)

    assert dit_bias is not None
    torch.testing.assert_close(dit_bias, torch.zeros_like(dit_bias))
    dit_bias.sum().backward()
    assert model.spk_dit_gate.grad is not None
    assert model.spk_to_dit.weight.grad is not None
    torch.testing.assert_close(model.spk_dit_gate.grad, torch.zeros_like(model.spk_dit_gate.grad))
    torch.testing.assert_close(
        model.spk_to_dit.weight.grad,
        torch.zeros_like(model.spk_to_dit.weight.grad),
    )


def test_speaker_dit_acoustic_target_masks_semantic_half(model):
    centroids = torch.randn(2, model.speaker_embed_dim)
    spk_mask = torch.tensor([[1, 0], [1, 0]], dtype=torch.float32)
    original_target = model.config.speaker_dit_injection_target
    original_gate = model.spk_dit_gate.detach().clone()
    try:
        model.config.speaker_dit_injection_target = "acoustic"
        with torch.no_grad():
            model.spk_dit_gate.fill_(1.0)

        _, dit_bias = model._speaker_step_biases(centroids, spk_mask, dtype=torch.float32)

        semantic_width = dit_bias.shape[-1] // 2
        torch.testing.assert_close(
            dit_bias[:, :semantic_width],
            torch.zeros_like(dit_bias[:, :semantic_width]),
        )
        assert torch.count_nonzero(dit_bias[:, semantic_width:]) > 0
    finally:
        model.config.speaker_dit_injection_target = original_target
        with torch.no_grad():
            model.spk_dit_gate.copy_(original_gate)


def test_stop_context_zero_gate_preserves_semantic_hidden(model):
    semantic = torch.randn(2, 3, model.config.vox_lm_config.hidden_size)
    residual = torch.randn_like(semantic)

    torch.testing.assert_close(model._stop_context_hidden(semantic, residual), semantic)
    model.zero_grad(set_to_none=True)
    learnable = model._stop_context_hidden(torch.zeros_like(semantic), torch.ones_like(residual))
    learnable.sum().backward()
    assert model.stop_context_gate.grad is not None
    assert model.stop_context_gate.grad.abs().item() > 0
    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.stop_context_gate.fill_(1.0)
    assert not torch.equal(model._stop_context_hidden(semantic, residual), semantic)
    with torch.no_grad():
        model.stop_context_gate.zero_()


def test_continuation_adapter_is_zero_init_and_row_selective():
    local_model = _generation_model()
    hidden_size = local_model.config.vox_lm_config.hidden_size
    hidden = torch.randn(2, 4, hidden_size)
    positions = torch.tensor(
        [
            [False, True, True, False],
            [False, True, True, False],
        ]
    )

    initial = local_model._apply_continuation_adapter(
        hidden,
        torch.tensor([True, False]),
        positions,
    )
    assert torch.equal(initial, hidden)

    with torch.no_grad():
        local_model.continuation_adapter.up_proj.weight.fill_(0.01)
    adapted = local_model._apply_continuation_adapter(
        hidden,
        torch.tensor([True, False]),
        positions,
    )

    assert torch.equal(adapted[0, ~positions[0]], hidden[0, ~positions[0]])
    assert not torch.equal(adapted[0, positions[0]], hidden[0, positions[0]])
    assert torch.equal(adapted[1], hidden[1])


def test_continuation_adapter_keeps_zero_grad_path_for_empty_ddp_rows():
    local_model = _generation_model()
    set_training_stage(local_model, "continuation-adapter")
    hidden_size = local_model.config.vox_lm_config.hidden_size
    hidden = torch.randn(1, 3, hidden_size)

    output = local_model._apply_continuation_adapter(
        hidden,
        torch.tensor([False]),
        torch.zeros(1, 3, dtype=torch.bool),
    )
    output.sum().backward()

    assert torch.equal(output, hidden)
    assert all(parameter.grad is not None for parameter in local_model.continuation_adapter.parameters())


def test_continuation_dit_adapter_is_zero_init_and_row_selective():
    local_model = _generation_model()
    hidden_size = local_model.config.dit_config.hidden_dim * 2
    hidden = torch.randn(2, 4, hidden_size)
    positions = torch.tensor(
        [
            [False, True, True, False],
            [False, True, True, False],
        ]
    )

    initial = local_model._apply_continuation_dit_adapter(
        hidden,
        torch.tensor([True, False]),
        positions,
    )
    assert torch.equal(initial, hidden)

    with torch.no_grad():
        local_model.continuation_dit_adapter.up_proj.weight.fill_(0.01)
    adapted = local_model._apply_continuation_dit_adapter(
        hidden,
        torch.tensor([True, False]),
        positions,
    )

    assert torch.equal(adapted[0, ~positions[0]], hidden[0, ~positions[0]])
    assert not torch.equal(adapted[0, positions[0]], hidden[0, positions[0]])
    assert torch.equal(adapted[1], hidden[1])


def test_continuation_dit_adapter_supports_per_row_ramp_scale():
    local_model = _generation_model()
    hidden_size = local_model.config.dit_config.hidden_dim * 2
    hidden = torch.randn(2, hidden_size)
    with torch.no_grad():
        local_model.continuation_dit_adapter.up_proj.weight.fill_(0.01)

    adapted = local_model._apply_continuation_dit_adapter(
        hidden,
        torch.tensor([True, True]),
        torch.tensor([0.0, 1.0]),
    )

    assert torch.equal(adapted[0], hidden[0])
    assert not torch.equal(adapted[1], hidden[1])


def test_old_checkpoint_missing_recovery_modules_loads_non_strict():
    old_model = _generation_model()
    removed_prefixes = (
        "duration_head.",
        "remaining_head.",
        "spk_to_vox.",
        "spk_to_res.",
        "spk_to_dit.",
        "spk_vox_gate",
        "spk_res_gate",
        "spk_dit_gate",
        "stop_context_proj.",
        "stop_context_gate",
        "stop_progress_scale",
        "stop_progress_bias",
        "continuation_adapter.",
        "continuation_dit_adapter.",
    )
    legacy_state = {
        name: value
        for name, value in old_model.state_dict().items()
        if not name.startswith(removed_prefixes)
    }
    restored = _generation_model()

    missing, unexpected = restored.load_state_dict(legacy_state, strict=False)

    assert any(name.startswith("duration_head.") for name in missing)
    assert any(name.startswith("remaining_head.") for name in missing)
    assert any(name.startswith("spk_to_vox.") for name in missing)
    assert any(name.startswith("spk_to_res.") for name in missing)
    assert any(name.startswith("stop_context_proj.") for name in missing)
    assert "stop_progress_scale" in missing
    assert "stop_progress_bias" in missing
    assert any(name.startswith("continuation_adapter.") for name in missing)
    assert any(name.startswith("continuation_dit_adapter.") for name in missing)
    assert unexpected == []
    assert restored.spk_vox_gate.item() == 0.0
    assert restored.spk_res_gate.item() == 0.0
    assert restored.stop_context_gate.item() == 0.0
    assert restored.stop_progress_scale.item() == 0.0
    assert restored.stop_progress_bias.item() == 0.0


def test_stop_progress_calibrator_is_zero_compatible_and_monotonic():
    local_model = _generation_model()
    hidden_size = local_model.config.vox_lm_config.hidden_size
    hidden = torch.randn(1, 2, hidden_size)
    legacy_logits = local_model.stop_head(local_model.stop_actn(local_model.stop_proj(hidden)))

    zero_logits = local_model._stop_logits(
        hidden,
        generated_steps=torch.tensor([[2.0, 20.0]]),
        speech_units=torch.tensor([10.0]),
    )
    torch.testing.assert_close(zero_logits, legacy_logits, rtol=0.0, atol=0.0)

    with torch.no_grad():
        local_model.stop_progress_scale.fill_(4.0)
    calibrated = local_model._stop_logits(
        hidden,
        generated_steps=torch.tensor([[2.0, 20.0]]),
        speech_units=torch.tensor([10.0]),
    )
    adjustment = (calibrated - legacy_logits)[..., 1] - (calibrated - legacy_logits)[..., 0]
    assert adjustment[0, 1] > adjustment[0, 0]


def test_stop_progress_can_use_predicted_duration_denominator():
    local_model = _generation_model()
    hidden_size = local_model.config.vox_lm_config.hidden_size
    hidden = torch.randn(1, 1, hidden_size)
    with torch.no_grad():
        local_model.stop_progress_scale.fill_(4.0)
        local_model.stop_progress_bias.zero_()

    before = local_model._stop_logits(
        hidden,
        generated_steps=8,
        speech_units=4,
        progress_target_steps=torch.tensor([12.0]),
    )
    after = local_model._stop_logits(
        hidden,
        generated_steps=16,
        speech_units=4,
        progress_target_steps=torch.tensor([12.0]),
    )

    assert after[..., 1].item() > before[..., 1].item()
    assert after[..., 0].item() < before[..., 0].item()


def test_duration_head_and_expected_stop_length_shapes(model):
    hidden = torch.randn(2, model.config.vox_lm_config.hidden_size)
    assert model.duration_head(hidden).shape == (2, 1)
    logits = torch.tensor([[[4.0, -4.0], [0.0, 0.0], [-4.0, 4.0]]])
    mask = torch.ones(1, 3)
    expected = model._expected_stop_lengths(logits, mask)
    assert expected.shape == (1,)
    assert 1.0 <= expected.item() <= 3.0


def test_remaining_head_zero_init_and_target_layout():
    model = _generation_model()
    hidden = torch.randn(1, 5, model.config.vox_lm_config.hidden_size)
    prediction = model._remaining_log_prediction(hidden)
    remaining, mask = model._remaining_targets(
        torch.tensor([[0.0, 1.0, 1.0, 1.0, 0.0]])
    )

    torch.testing.assert_close(prediction, torch.zeros_like(prediction))
    assert mask.tolist() == [[False, True, True, True, False]]
    assert remaining[mask].tolist() == [2.0, 1.0, 0.0]


def test_remaining_head_zero_residual_tracks_duration_progress_prior():
    model = _generation_model()
    hidden = torch.randn(1, 3, model.config.vox_lm_config.hidden_size)
    emitted = torch.tensor([[1.0, 2.0, 3.0]])
    total = torch.tensor([[6.0]])

    prediction = model._remaining_log_prediction(
        hidden,
        emitted_steps=emitted,
        total_steps_prior=total,
    )

    torch.testing.assert_close(prediction, torch.log1p(torch.tensor([[5.0, 4.0, 3.0]])))


def test_remaining_head_requires_complete_progress_prior():
    model = _generation_model()
    hidden = torch.randn(1, model.config.vox_lm_config.hidden_size)

    with pytest.raises(ValueError, match="must be provided together"):
        model._remaining_log_prediction(hidden, emitted_steps=torch.tensor([1.0]))


def test_remaining_guidance_is_exactly_inert_at_zero_strength():
    guided, bias = _remaining_guided_stop_probability(
        0.4375,
        remaining_log_prediction=math.log1p(20.0),
        strength=0.0,
        stop_remaining_steps=0.5,
    )

    assert guided == 0.4375
    assert bias == 0.0


def test_remaining_guidance_suppresses_early_stop_and_favors_endpoint():
    early, early_bias = _remaining_guided_stop_probability(
        0.5,
        remaining_log_prediction=math.log1p(12.0),
        strength=1.0,
        stop_remaining_steps=0.5,
    )
    endpoint, endpoint_bias = _remaining_guided_stop_probability(
        0.5,
        remaining_log_prediction=0.0,
        strength=1.0,
        stop_remaining_steps=0.5,
    )

    assert early < 0.5 < endpoint
    assert early_bias < 0.0 < endpoint_bias


def test_duration_head_starts_from_calibrated_pace_prior():
    model = _generation_model()
    hidden = torch.randn(2, 4, model.config.vox_lm_config.hidden_size)
    tokens = torch.tensor(
        [
            [10, model.audio_start_token, 0, 0],
            [10, 11, 12, model.audio_start_token],
        ]
    )

    log_ratio, predicted = model._duration_prediction(hidden, tokens, speech_units=torch.tensor([4, 9]))

    torch.testing.assert_close(log_ratio, torch.full((2,), torch.log(torch.tensor(1.5))))
    torch.testing.assert_close(predicted, torch.tensor([6.5, 14.0]))


def test_duration_head_reset_restores_prior_without_reinitializing_feature_basis():
    model = _generation_model()
    feature_weight = model.duration_head[0].weight.detach().clone()
    with torch.no_grad():
        model.duration_head[-1].weight.normal_()
        model.duration_head[-1].bias.fill_(3.0)

    model.reset_duration_head_to_prior()

    torch.testing.assert_close(model.duration_head[0].weight, feature_weight)
    torch.testing.assert_close(model.duration_head[-1].weight, torch.zeros_like(model.duration_head[-1].weight))
    torch.testing.assert_close(model.duration_head[-1].bias, torch.log(torch.tensor([1.5])))


def test_duration_prediction_uses_audio_start_state_and_speech_units():
    model = _generation_model()
    with torch.no_grad():
        for parameter in model.duration_head.parameters():
            parameter.zero_()
        model.duration_head[-1].bias.fill_(torch.log(torch.tensor(16.0 / 5.0)))
    hidden = torch.randn(1, 4, model.config.vox_lm_config.hidden_size)
    tokens = torch.tensor([[10, 11, model.audio_start_token, 0]])

    _, predicted = model._duration_prediction(hidden, tokens, speech_units=4)

    torch.testing.assert_close(predicted, torch.tensor([15.0]), atol=1.0e-5, rtol=0.0)


def test_boundary_diffusion_weights_only_touch_target_edges(model):
    loss_mask = torch.tensor([[0.0, 1.0, 1.0, 1.0, 1.0, 0.0]])
    weighted = model._boundary_weights(
        loss_mask,
        start_patches=2,
        end_patches=1,
        start_weight=1.5,
        end_weight=2.0,
    )
    assert weighted.tolist() == [[0.0, 1.5, 1.5, 1.0, 2.0, 0.0]]


def test_training_decoder_sample_retains_gradient_to_conditioning(model):
    mu = torch.randn(
        2,
        model.config.dit_config.hidden_dim * 2,
        requires_grad=True,
    )
    cond = torch.randn(2, model.feat_dim, model.patch_size)

    sample = model._sample_decoder_with_grad(
        mu=mu,
        patch_size=model.patch_size,
        cond=cond,
        n_timesteps=2,
    )

    assert sample.requires_grad
    sample.square().mean().backward()
    assert mu.grad is not None
    assert torch.isfinite(mu.grad).all()
    assert mu.grad.abs().sum().item() > 0


def test_special_tokens_use_padding_region_when_declared():
    cfg = tiny_config()
    cfg.barbet_config["vocab_size"] = 72  # simulated Megatron-padded embedding
    cfg.barbet_effective_vocab_size = 64  # ids the tokenizer actually uses
    barbet_cfg, ids = cfg.resolve_barbet_config()
    assert ids == {
        "audio_start": 64,
        "audio_end": 65,
        "ref_audio_start": 66,
        "ref_audio_end": 67,
        "spk": 68,
    }
    assert barbet_cfg.vocab_size == 72, "padding region must absorb the special tokens without growth"


def test_special_tokens_pangolin_contract_autodetect():
    from barbet.configuration_barbet import EFFECTIVE_VOCAB_SIZE, MEGATRON_PADDED_VOCAB_SIZE

    cfg = tiny_config()
    cfg.barbet_config["vocab_size"] = MEGATRON_PADDED_VOCAB_SIZE
    barbet_cfg, ids = cfg.resolve_barbet_config()
    assert ids["audio_start"] == EFFECTIVE_VOCAB_SIZE
    assert ids["ref_audio_end"] == EFFECTIVE_VOCAB_SIZE + 3
    assert ids["spk"] == EFFECTIVE_VOCAB_SIZE + 4
    assert barbet_cfg.vocab_size == MEGATRON_PADDED_VOCAB_SIZE


def test_training_forward_losses(model):
    if not torch.cuda.is_available():
        pytest.skip("training forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(1)
    model.to("cuda")
    B, T = 2, 10
    P, D = model.patch_size, model.feat_dim
    n_text = 4

    text_tokens = torch.randint(0, 64, (B, T), device="cuda")
    text_mask = torch.zeros(B, T, device="cuda")
    text_mask[:, :n_text] = 1
    audio_mask = 1 - text_mask
    audio_feats = torch.randn(B, T, P, D, device="cuda")
    loss_mask = audio_mask.clone()
    labels = torch.zeros(B, T, dtype=torch.long, device="cuda")
    labels[:, -1] = 1

    try:
        out = model(
            text_tokens=text_tokens,
            text_mask=text_mask,
            audio_feats=audio_feats,
            audio_mask=audio_mask,
            loss_mask=loss_mask,
            position_ids=torch.arange(T, device="cuda").expand(B, -1),
            labels=labels,
        )

        assert torch.isfinite(out["loss/diff"]), "diffusion loss must be finite"
        assert torch.isfinite(out["loss/stop"]), "stop loss must be finite"
        assert out["tslm_hidden"].shape == (B, T, model.config.vox_lm_config.hidden_size)
        assert out["feat_gt"].shape == (B, D, T * P)

        total = out["loss/diff"] + out["loss/stop"]
        total.backward()
        grad = model.tslm_adapter.proj.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
        model.zero_grad(set_to_none=True)
    finally:
        model.to("cpu")


def test_sample_generate_autocast_matches_feature_buffer_dtype(model):
    if not torch.cuda.is_available():
        pytest.skip("sample generation forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(19)
    original_dtype = model.config.dtype
    model.config.dtype = "bfloat16"
    model.to(device="cuda", dtype=torch.bfloat16)
    batch_size, seq_len = 1, 8
    patch_size, feat_dim = model.patch_size, model.feat_dim
    text_length = 4
    text_tokens = torch.randint(0, 64, (batch_size, seq_len), device="cuda")
    text_mask = torch.zeros(batch_size, seq_len, device="cuda")
    text_mask[:, :text_length] = 1
    audio_mask = 1 - text_mask
    loss_mask = audio_mask.clone()
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long, device="cuda")
    labels[:, -1] = 1

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(
                text_tokens=text_tokens,
                text_mask=text_mask,
                audio_feats=torch.randn(
                    batch_size,
                    seq_len,
                    patch_size,
                    feat_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                ),
                audio_mask=audio_mask,
                loss_mask=loss_mask,
                position_ids=torch.arange(seq_len, device="cuda").expand(batch_size, -1),
                labels=labels,
                sample_generate=True,
                sample_generate_timesteps=1,
            )
        assert outputs["feat_pred"].dtype == torch.bfloat16
        outputs["feat_pred"].float().square().mean().backward()
        assert any(
            parameter.grad is not None and torch.isfinite(parameter.grad).all()
            for parameter in model.feat_decoder.parameters()
        )
    finally:
        model.zero_grad(set_to_none=True)
        model.to(device="cpu", dtype=torch.float32)
        model.config.dtype = original_dtype


def test_duration_head_stage_cuda_backward_updates_only_duration_parameters(model):
    if not torch.cuda.is_available():
        pytest.skip("duration-head forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(17)
    set_training_stage(model, "duration-head")
    model.to("cuda")
    with torch.no_grad():
        model.duration_head[-1].weight.normal_()
        model.duration_head[-1].bias.fill_(3.0)
    model.reset_duration_head_to_prior()
    torch.testing.assert_close(
        model.duration_head[-1].weight,
        torch.zeros_like(model.duration_head[-1].weight),
    )
    torch.testing.assert_close(model.duration_head[-1].bias, torch.log(torch.tensor([1.5], device="cuda")))
    batch_size, seq_len = 2, 10
    patch_size, feat_dim = model.patch_size, model.feat_dim
    text_length = 4
    text_tokens = torch.randint(0, 64, (batch_size, seq_len), device="cuda")
    text_mask = torch.zeros(batch_size, seq_len, device="cuda")
    text_mask[:, :text_length] = 1
    audio_mask = 1 - text_mask
    loss_mask = audio_mask.clone()
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long, device="cuda")
    labels[:, -1] = 1
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=3.0e-4,
    )
    before = {name: parameter.detach().clone() for name, parameter in model.duration_head.named_parameters()}

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outputs = model(
                text_tokens=text_tokens,
                text_mask=text_mask,
                audio_feats=torch.randn(batch_size, seq_len, patch_size, feat_dim, device="cuda"),
                audio_mask=audio_mask,
                loss_mask=loss_mask,
                position_ids=torch.arange(seq_len, device="cuda").expand(batch_size, -1),
                labels=labels,
                speech_units=torch.tensor([4.0, 5.0], device="cuda"),
            )
        outputs["loss/duration"].backward()

        duration_grads = [parameter.grad for parameter in model.duration_head.parameters()]
        assert any(grad is not None and grad.abs().sum().item() > 0 for grad in duration_grads)
        assert all(grad is None or torch.isfinite(grad).all() for grad in duration_grads)
        assert all(
            parameter.grad is None
            for name, parameter in model.named_parameters()
            if not name.startswith("duration_head.")
        )
        optimizer.step()
        assert any(
            not torch.equal(before[name], parameter.detach())
            for name, parameter in model.duration_head.named_parameters()
        )
    finally:
        model.zero_grad(set_to_none=True)
        model.to("cpu")
        set_training_stage(model, "full")


def test_overrun_stop_forward_outputs(model):
    if not torch.cuda.is_available():
        pytest.skip("overrun stop forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(11)
    model.to("cuda")
    B, T = 2, 8
    P, D = model.patch_size, model.feat_dim
    n_text = 4

    text_tokens = torch.randint(0, 64, (B, T), device="cuda")
    text_mask = torch.zeros(B, T, device="cuda")
    text_mask[:, :n_text] = 1
    audio_mask = 1 - text_mask
    audio_feats = torch.randn(B, T, P, D, device="cuda")
    loss_mask = audio_mask.clone()
    labels = torch.zeros(B, T, dtype=torch.long, device="cuda")
    labels[:, -1] = 1

    try:
        out = model(
            text_tokens=text_tokens,
            text_mask=text_mask,
            audio_feats=audio_feats,
            audio_mask=audio_mask,
            loss_mask=loss_mask,
            position_ids=torch.arange(T, device="cuda").expand(B, -1),
            labels=labels,
            overrun_stop_generate=True,
            overrun_stop_steps=2,
            overrun_stop_max_target_len=16,
            overrun_stop_n_timesteps=1,
            overrun_stop_min_len=1,
            overrun_stop_detach_backbone=True,
        )

        target_len = int(loss_mask[0].sum().item())
        assert out["overrun_stop_logits"].shape == (B, target_len + 2, 2)
        assert out["overrun_stop_labels"].shape == (B, target_len + 2)
        assert out["overrun_stop_weights"].shape == (B, target_len + 2)
        assert out["overrun_remaining_log_pred"].shape == (B, target_len + 2)
        assert out["overrun_remaining_target_steps"].shape == (B, target_len + 2)
        assert out["overrun_remaining_target_steps"][0].tolist() == [
            float(max(target_len - step, 0)) for step in range(1, target_len + 3)
        ]
        assert out["overrun_stop_labels"][:, : target_len - 1].sum().item() == 0
        assert out["overrun_stop_labels"][0, target_len - 1 :].tolist() == [1, 1, 1]
        assert out["overrun_stop_labels"][1, target_len - 1 :].tolist() == [1, 1, 1]
        assert out["overrun_stop_weights"][:, :2].sum().item() == 0.0

        model.zero_grad(set_to_none=True)
        out["overrun_stop_logits"].sum().backward()
        assert model.stop_head.weight.grad is not None
        assert model.stop_proj.weight.grad is not None
        assert all(param.grad is None for param in model.base_lm.parameters())
    finally:
        model.to("cpu")


def test_overrun_stop_checkpoint_backbone_preserves_bridge_gradients(model):
    if not torch.cuda.is_available():
        pytest.skip("overrun stop forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(12)
    model.to("cuda")
    batch_size, seq_len, n_text = 1, 6, 4
    patch_size, feat_dim = model.patch_size, model.feat_dim
    text_tokens = torch.randint(0, 64, (batch_size, seq_len), device="cuda")
    text_mask = torch.zeros(batch_size, seq_len, device="cuda")
    text_mask[:, :n_text] = 1
    audio_mask = 1 - text_mask
    audio_feats = torch.randn(batch_size, seq_len, patch_size, feat_dim, device="cuda")
    loss_mask = audio_mask.clone()
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long, device="cuda")
    labels[:, -1] = 1

    try:
        model.zero_grad(set_to_none=True)
        out = model(
            text_tokens=text_tokens,
            text_mask=text_mask,
            audio_feats=audio_feats,
            audio_mask=audio_mask,
            loss_mask=loss_mask,
            position_ids=torch.arange(seq_len, device="cuda").expand(batch_size, -1),
            labels=labels,
            overrun_stop_generate=True,
            overrun_stop_steps=1,
            overrun_stop_max_target_len=16,
            overrun_stop_n_timesteps=1,
            overrun_stop_min_len=1,
            overrun_stop_detach_backbone=False,
            overrun_stop_checkpoint_backbone=True,
        )

        out["overrun_stop_logits"].sum().backward()
        bridge_grad = next(model.enc_to_tslm_proj.parameters()).grad
        assert bridge_grad is not None
        assert torch.isfinite(bridge_grad).all()
    finally:
        model.zero_grad(set_to_none=True)
        model.to("cpu")


def test_generated_context_stop_preserves_prefix_and_filters_long_rows(model, monkeypatch):
    torch.manual_seed(13)
    batch_size, seq_len = 2, 6
    patch_size, feat_dim = model.patch_size, model.feat_dim
    barbet_hidden = model.barbet_config.hidden_size
    dit_hidden = model.config.dit_config.hidden_dim * 2

    text_tokens = torch.randint(0, 64, (batch_size, seq_len))
    text_mask = torch.ones(batch_size, seq_len)
    audio_mask = torch.zeros(batch_size, seq_len)
    loss_mask = torch.zeros(batch_size, seq_len)
    text_mask[0, 4:] = 0
    audio_mask[0, 4:] = 1
    loss_mask[0, 4:] = 1
    text_mask[1, 2:] = 0
    audio_mask[1, 2:] = 1
    loss_mask[1, 2:] = 1
    audio_feats = torch.arange(
        batch_size * seq_len * patch_size * feat_dim,
        dtype=torch.float32,
    ).reshape(batch_size, seq_len, patch_size, feat_dim).to(torch.bfloat16)
    text_embed = torch.randn(batch_size, seq_len, barbet_hidden, requires_grad=True)
    acoustic_hidden = torch.randn(batch_size * seq_len, dit_hidden, requires_grad=True)
    feat_cond = torch.randn(batch_size * seq_len, patch_size, feat_dim)
    captured = {}

    def fake_sample(**kwargs):
        captured["sample_count"] = int(kwargs["mu"].size(0))
        return torch.full(
            (kwargs["mu"].size(0), feat_dim, patch_size),
            99.0,
            device=kwargs["mu"].device,
            dtype=torch.float32,
        )

    def fake_encoder(value):
        captured["mixed_audio"] = value.detach().clone()
        pooled = value.float().mean(dim=2)
        return torch.cat((pooled, pooled), dim=-1)

    monkeypatch.setattr(model, "_sample_decoder_with_grad", fake_sample)
    monkeypatch.setattr(model.feat_encoder, "forward", fake_encoder)
    monkeypatch.setattr(model.base_lm, "forward", lambda inputs_embeds: inputs_embeds)
    monkeypatch.setattr(model.fsq_layer, "forward", lambda hidden: hidden)
    monkeypatch.setattr(
        model.residual_lm,
        "forward",
        lambda inputs_embeds, is_causal: (inputs_embeds, None),
    )

    logits, sample_mask = model._generated_context_stop_training(
        text_tokens=text_tokens,
        text_mask=text_mask,
        audio_feats=audio_feats,
        audio_mask=audio_mask,
        loss_mask=loss_mask,
        text_embed=text_embed,
        dit_hidden=acoustic_hidden,
        feat_cond=feat_cond,
        sample_n_timesteps=2,
        sample_cfg_value=1.6,
        max_target_len=2,
        detach_acoustic=True,
        detach_backbone=False,
        speaker_centroids=None,
        spk_mask=None,
        speaker_vox_bias=None,
    )

    assert logits.shape == (batch_size, seq_len, 2)
    assert captured["sample_count"] == 2
    torch.testing.assert_close(sample_mask[0], loss_mask[0])
    assert sample_mask[1].sum().item() == 0
    torch.testing.assert_close(
        captured["mixed_audio"][0, :4],
        audio_feats[0, :4].to(captured["mixed_audio"].dtype),
    )
    torch.testing.assert_close(
        captured["mixed_audio"][0, 4:],
        torch.full_like(captured["mixed_audio"][0, 4:], 99.0),
    )
    torch.testing.assert_close(
        captured["mixed_audio"][1],
        audio_feats[1].to(captured["mixed_audio"].dtype),
    )

    model.zero_grad(set_to_none=True)
    (logits * sample_mask.unsqueeze(-1)).sum().backward()
    assert model.stop_head.weight.grad is not None
    assert model.tslm_adapter.proj.weight.grad is not None
    assert acoustic_hidden.grad is None


def test_generated_context_stop_forward_outputs(model):
    if not torch.cuda.is_available():
        pytest.skip("generated-context stop forward uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(17)
    model.to("cuda")
    batch_size, seq_len = 2, 8
    patch_size, feat_dim = model.patch_size, model.feat_dim
    text_count = 4

    text_tokens = torch.randint(0, 64, (batch_size, seq_len), device="cuda")
    text_mask = torch.zeros(batch_size, seq_len, device="cuda")
    text_mask[:, :text_count] = 1
    audio_mask = 1 - text_mask
    audio_feats = torch.randn(batch_size, seq_len, patch_size, feat_dim, device="cuda")
    loss_mask = audio_mask.clone()
    labels = torch.zeros(batch_size, seq_len, dtype=torch.long, device="cuda")
    labels[:, -1] = 1

    try:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            out = model(
                text_tokens=text_tokens,
                text_mask=text_mask,
                audio_feats=audio_feats,
                audio_mask=audio_mask,
                loss_mask=loss_mask,
                position_ids=torch.arange(seq_len, device="cuda").expand(batch_size, -1),
                labels=labels,
                sample_stop_generate=True,
                sample_stop_n_timesteps=1,
                sample_stop_cfg_value=1.6,
                sample_stop_max_target_len=16,
                sample_stop_detach_acoustic=True,
                sample_stop_detach_backbone=False,
            )

        assert out["sample_stop_logits"].shape == (batch_size, seq_len, 2)
        torch.testing.assert_close(out["sample_stop_mask"], loss_mask)

        model.zero_grad(set_to_none=True)
        (out["sample_stop_logits"] * loss_mask.unsqueeze(-1)).sum().backward()
        assert model.stop_head.weight.grad is not None
        assert model.tslm_adapter.proj.weight.grad is not None
        assert all(parameter.grad is None for parameter in model.feat_decoder.parameters())
    finally:
        model.to("cpu")


def test_inference_loop_generates_latents(model):
    if not torch.cuda.is_available():
        pytest.skip("inference loop uses Barbet/Mamba kernels and requires CUDA")
    torch.manual_seed(2)
    model.to("cuda")
    model.eval()
    T_text = 6
    P, D = model.patch_size, model.feat_dim

    text = torch.randint(0, 64, (1, T_text), device="cuda")
    text[0, -1] = model.audio_start_token
    text_mask = torch.ones(1, T_text, dtype=torch.int32, device="cuda")
    audio_mask = torch.zeros(1, T_text, dtype=torch.int32, device="cuda")
    feat = torch.zeros(1, T_text, P, D, device="cuda")

    try:
        feat_pred, generated_feat = model.inference(
            text,
            text_mask,
            feat,
            audio_mask,
            min_len=2,
            max_len=5,
            inference_timesteps=2,
            cfg_value=1.5,
        )

        assert feat_pred.dim() == 3 and feat_pred.shape[0] == 1 and feat_pred.shape[1] == D
        assert feat_pred.shape[2] % P == 0 and 1 <= feat_pred.shape[2] // P <= 5
        assert generated_feat.shape[-2:] == (P, D)
        assert torch.isfinite(feat_pred).all()
    finally:
        model.to("cpu")


def test_stage_freezing(model):
    set_training_stage(model, "bridge")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert all(n.startswith(("enc_to_tslm_proj.", "tslm_adapter.")) for n in trainable)
    assert any(n.startswith("tslm_adapter.") for n in trainable)

    set_training_stage(model, "speaker")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith("speaker_projector.") for n in trainable)

    set_training_stage(model, "tslm")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("base_lm.") for n in trainable)
    assert any(n.startswith("speaker_projector.") for n in trainable)
    assert not any(n.startswith(("residual_lm.", "feat_decoder.", "feat_encoder.")) for n in trainable)

    set_training_stage(model, "endpoint")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("stop_head.") for n in trainable)
    assert any(n.startswith("duration_head.") for n in trainable)
    assert any(n.startswith("base_lm.") for n in trainable)
    endpoint_prefixes = (
        "base_lm.",
        "enc_to_tslm_proj.",
        "tslm_adapter.",
        "stop_proj.",
        "stop_head.",
        "duration_head.",
        "remaining_head.",
        "stop_context_proj.",
        "stop_context_gate",
        "stop_progress_scale",
        "stop_progress_bias",
    )
    assert all(n.startswith(endpoint_prefixes) for n in trainable)

    set_training_stage(model, "endpoint-head")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    endpoint_head_prefixes = (
        "stop_proj.",
        "stop_head.",
        "duration_head.",
        "remaining_head.",
        "stop_progress_scale",
        "stop_progress_bias",
    )
    assert any(n.startswith("stop_proj.") for n in trainable)
    assert any(n.startswith("stop_head.") for n in trainable)
    assert any(n.startswith("duration_head.") for n in trainable)
    assert all(n.startswith(endpoint_head_prefixes) for n in trainable)
    assert not any(n.startswith(("base_lm.", "enc_to_tslm_proj.", "tslm_adapter.")) for n in trainable)

    set_training_stage(model, "endpoint-bridge")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    endpoint_bridge_prefixes = (
        "enc_to_tslm_proj.",
        "tslm_adapter.",
        "stop_proj.",
        "stop_head.",
        "duration_head.",
        "remaining_head.",
        "stop_progress_scale",
        "stop_progress_bias",
    )
    assert any(n.startswith("enc_to_tslm_proj.") for n in trainable)
    assert any(n.startswith("tslm_adapter.") for n in trainable)
    assert any(n.startswith("stop_head.") for n in trainable)
    assert all(n.startswith(endpoint_bridge_prefixes) for n in trainable)
    assert not any(n.startswith(("base_lm.", "speaker_projector.", "residual_lm.", "feat_decoder.")) for n in trainable)

    set_training_stage(model, "endpoint-context")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    endpoint_context_prefixes = endpoint_head_prefixes + (
        "stop_context_proj.",
        "stop_context_gate",
    )
    assert any(n.startswith("stop_context_proj.") for n in trainable)
    assert "stop_context_gate" in trainable
    assert any(n.startswith("stop_head.") for n in trainable)
    assert all(n.startswith(endpoint_context_prefixes) for n in trainable)
    assert not any(n.startswith(("base_lm.", "enc_to_tslm_proj.", "tslm_adapter.", "residual_lm.")) for n in trainable)

    set_training_stage(model, "endpoint-progress")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"stop_progress_scale", "stop_progress_bias"}

    set_training_stage(model, "duration-head")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith("duration_head.") for n in trainable)

    set_training_stage(model, "duration-output")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"duration_head.2.weight", "duration_head.2.bias"}

    set_training_stage(model, "remaining-head")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith("remaining_head.") for n in trainable)

    set_training_stage(model, "speaker-dit")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert any(n.startswith("spk_to_dit.") for n in trainable)
    assert "spk_dit_gate" in trainable
    assert all(n.startswith(("spk_to_dit.", "spk_dit_gate")) for n in trainable)
    assert not any(n.startswith(("speaker_projector.", "spk_to_vox.")) for n in trainable)

    set_training_stage(model, "speaker-residual")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("spk_to_res.") for n in trainable)
    assert "spk_res_gate" in trainable
    assert all(n.startswith(("spk_to_res.", "spk_res_gate")) for n in trainable)
    assert not any(n.startswith(("speaker_projector.", "spk_to_vox.", "spk_to_dit.")) for n in trainable)

    set_training_stage(model, "speaker-residual-plus")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    speaker_residual_plus_prefixes = ("spk_to_res.", "spk_res_gate", "res_to_dit_proj.")
    assert any(n.startswith("spk_to_res.") for n in trainable)
    assert "spk_res_gate" in trainable
    assert any(n.startswith("res_to_dit_proj.") for n in trainable)
    assert all(n.startswith(speaker_residual_plus_prefixes) for n in trainable)
    assert not any(
        n.startswith(("base_lm.", "speaker_projector.", "lm_to_dit_proj.", "feat_decoder."))
        for n in trainable
    )

    set_training_stage(model, "speaker-plus")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("spk_to_vox.") for n in trainable)
    assert "spk_vox_gate" in trainable
    speaker_plus_prefixes = (
        "speaker_projector.",
        "spk_to_vox.",
        "spk_to_res.",
        "spk_to_dit.",
        "spk_vox_gate",
        "spk_res_gate",
        "spk_dit_gate",
    )
    assert all(n.startswith(speaker_plus_prefixes) for n in trainable)

    set_training_stage(model, "speaker-tslm")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    speaker_tslm_prefixes = (
        "enc_to_tslm_proj.",
        "tslm_adapter.",
        "base_lm.",
    ) + speaker_plus_prefixes
    assert any(n.startswith("base_lm.") for n in trainable)
    assert any(n.startswith("enc_to_tslm_proj.") for n in trainable)
    assert any(n.startswith("speaker_projector.") for n in trainable)
    assert all(n.startswith(speaker_tslm_prefixes) for n in trainable)
    assert not any(n.startswith(("stop_head.", "duration_head.", "residual_lm.")) for n in trainable)

    set_training_stage(model, "endpoint-speaker")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("base_lm.") for n in trainable)
    assert any(n.startswith("speaker_projector.") for n in trainable)
    assert any(n.startswith("stop_head.") for n in trainable)
    assert all(n.startswith(endpoint_prefixes + speaker_plus_prefixes) for n in trainable)

    set_training_stage(model, "longform")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert any(n.startswith("fusion_concat_proj.") for n in trainable)
    longform_prefixes = endpoint_prefixes + speaker_plus_prefixes + (
        "fusion_concat_proj.",
        "lm_to_dit_proj.",
        "res_to_dit_proj.",
    )
    assert all(n.startswith(longform_prefixes) for n in trainable)

    set_training_stage(model, "continuation-adapter")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith("continuation_adapter.") for n in trainable)

    set_training_stage(model, "continuation-dit")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable
    assert all(n.startswith("continuation_dit_adapter.") for n in trainable)

    set_training_stage(model, "full")
    frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
    assert all(n.startswith("audio_vae.") for n in frozen)
