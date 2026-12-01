import importlib.util
import json
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch


def _load_module():
    spec = importlib.util.spec_from_file_location("evaluate_stability", "scripts/evaluate_stability.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _args(tmp_path, text_manifest):
    return SimpleNamespace(
        checkpoint="fake-checkpoint",
        output_dir=str(tmp_path / "evaluation"),
        text_manifest=str(text_manifest),
        target_audio_manifest="",
        reference_wav="",
        speaker_centroids="",
        speaker_id="",
        mode="null-speaker",
        num_seeds=2,
        seed=10,
        chunked_long_form=False,
        chunk_chars=80,
        min_chunk_chars=12,
        chunk_pause_sec=0.35,
        crossfade_ms=0.0,
        chunk_edge_fade_ms=0.0,
        chunk_rms_match_db=0.0,
        continuation_context_sec=0.0,
        continuation_prefix_text_units=25,
        fixed_chunk_seed=True,
        target_chars_per_sec=0.0,
        asr_backend="none",
        asr_command="",
        asr_model="",
        asr_device="cpu",
        asr_chunk_sec=30.0,
        asr_chunk_overlap_sec=1.0,
        speaker_encoder_backend="none",
        speaker_encoder="unused",
        speaker_encoder_device="cpu",
        speaker_window_sec=3.0,
        speaker_hop_sec=1.5,
        speaker_max_windows=12,
        device="cpu",
        inference_timesteps=1,
        cfg_value=1.0,
        min_len=2,
        max_len=100,
        stop_threshold=0.65,
        stop_consecutive=2,
        duration_stop_guidance="off",
        duration_prior_path="",
        duration_lower_quantile="q05",
        duration_upper_quantile="q99",
        duration_hazard_strength=1.0,
        duration_force_upper=True,
        collect_stop_probs=True,
        retry_badcase=False,
        retry_badcase_max_times=1,
        retry_badcase_ratio_threshold=2.0,
        oracle_window_steps=2,
        normal_only=False,
        leakage_margin=0.05,
        asr_outlier_cer=0.5,
    )


def test_target_cps_minimum_accounts_for_stop_hysteresis():
    module = _load_module()

    one_hit = module._target_cps_min_len("abcdefgh", 4.0, 0.04, 2, stop_consecutive=1)
    two_hits = module._target_cps_min_len("abcdefgh", 4.0, 0.04, 2, stop_consecutive=2)

    assert two_hits == one_hit - 1


def test_asr_scoring_ignores_case_and_punctuation():
    module = _load_module()

    cer, wer = module._score_text("等等，確認 OK 嗎？", "等等確認 ok 嗎")
    ratio, truncated = module._asr_endpoint_flags("等等，確認 OK 嗎？", "等等確認 ok 嗎")

    assert cer == 0.0
    assert wer == 0.0
    assert ratio == 1.0
    assert truncated is False


def test_asr_endpoint_flag_still_detects_missing_spoken_tail():
    module = _load_module()

    _, truncated = module._asr_endpoint_flags("請確認內容之後再繼續", "請確認內容")

    assert truncated is True


def test_quality_candidate_selection_balances_asr_speaker_and_truncation():
    module = _load_module()
    records = [
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.2,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 2,
            "cer": 0.04,
            "speaker_similarity_to_reference": 0.95,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "b",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.9,
            "sentence_final_truncation": True,
        },
        {
            "text_id": "b",
            "duration_variant": "normal",
            "seed": 2,
            "cer": 0.01,
            "speaker_similarity_to_reference": 0.8,
            "sentence_final_truncation": False,
        },
    ]

    selected = module._select_quality_candidate_indices(
        records,
        ["ref", "ref", "ref", "ref"],
        speaker_weight=0.2,
        boundary_speaker_weight=0.0,
        truncation_penalty=1.0,
        max_boundary_speaker_drop=None,
    )

    assert selected == [1, 3]


def test_quality_candidate_selection_can_penalize_boundary_speaker_drift():
    module = _load_module()
    records = [
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.8,
            "begin_to_end_speaker_drop": 0.4,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 2,
            "cer": 0.01,
            "speaker_similarity_to_reference": 0.8,
            "begin_to_end_speaker_drop": 0.0,
            "sentence_final_truncation": False,
        },
    ]

    selected = module._select_quality_candidate_indices(
        records,
        ["ref", "ref"],
        speaker_weight=0.05,
        boundary_speaker_weight=0.1,
        truncation_penalty=1.0,
        max_boundary_speaker_drop=None,
    )

    assert selected == [1]


def test_quality_candidate_selection_prefers_boundary_gate_and_falls_back():
    module = _load_module()
    records = [
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.9,
            "begin_to_end_speaker_drop": 0.2,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "a",
            "duration_variant": "normal",
            "seed": 2,
            "cer": 0.1,
            "speaker_similarity_to_reference": 0.7,
            "begin_to_end_speaker_drop": 0.02,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "b",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.8,
            "begin_to_end_speaker_drop": 0.2,
            "sentence_final_truncation": False,
        },
    ]

    selected = module._select_quality_candidate_indices(
        records,
        ["ref", "ref", "ref"],
        speaker_weight=0.05,
        boundary_speaker_weight=0.0,
        truncation_penalty=1.0,
        max_boundary_speaker_drop=0.03,
    )

    assert selected == [1, 2]


def test_quality_candidate_boundary_gate_includes_first_to_last_sentence_drift():
    module = _load_module()
    records = [
        {
            "text_id": "long",
            "duration_variant": "normal",
            "seed": 1,
            "cer": 0.0,
            "speaker_similarity_to_reference": 0.9,
            "begin_to_end_speaker_drop": 0.01,
            "first_to_last_sentence_speaker_drop": 0.2,
            "sentence_final_truncation": False,
        },
        {
            "text_id": "long",
            "duration_variant": "normal",
            "seed": 2,
            "cer": 0.1,
            "speaker_similarity_to_reference": 0.8,
            "begin_to_end_speaker_drop": 0.02,
            "first_to_last_sentence_speaker_drop": 0.03,
            "sentence_final_truncation": False,
        },
    ]

    selected = module._select_quality_candidate_indices(
        records,
        ["ref", "ref"],
        speaker_weight=0.05,
        boundary_speaker_weight=0.0,
        truncation_penalty=1.0,
        max_boundary_speaker_drop=0.03,
    )

    assert selected == [1]


def test_quality_candidate_rerank_writes_selected_summary(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(
        json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.full((3200,), 0.05), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    args = _args(tmp_path, manifest)
    args.candidate_rerank = "asr-speaker"
    args.candidate_speaker_weight = 0.05
    args.candidate_boundary_speaker_weight = 0.1
    args.candidate_max_boundary_speaker_drop = 0.03
    args.candidate_truncation_penalty = 1.0
    _, summary = module.run_evaluation(
        args,
        model=FakeModel(),
        asr_backend=lambda _path: "這是測試。",
        speaker_backend=lambda _path: torch.tensor([1.0, 0.0]),
    )

    assert summary["selected_sample_count"] == 1
    assert summary["selected_normal_cer_mean"] == 0.0
    assert (tmp_path / "evaluation" / "selected_samples.jsonl").exists()


def test_speaker_activity_trim_removes_only_low_energy_outer_tails():
    module = _load_module()
    sample_rate = 1000
    audio = np.concatenate(
        (
            np.zeros(500, dtype=np.float32),
            np.full(1000, 0.2, dtype=np.float32),
            np.zeros(700, dtype=np.float32),
        )
    )

    trimmed = module._trim_speaker_activity(audio, sample_rate)

    assert 1000 <= trimmed.size < audio.size
    assert np.count_nonzero(trimmed) == 1000
    assert np.max(np.abs(trimmed)) == np.float32(0.2)


def test_duration_variant_selection_can_isolate_exact_fixed():
    module = _load_module()

    variants = module._selected_generation_variants(12, 2, ["forced-fixed"])

    assert variants == [
        (
            "forced-fixed",
            {"min_len": 0, "max_len": 12, "force_length_steps": 12},
        )
    ]


def test_exact_fixed_variant_can_use_inline_target_audio(tmp_path):
    module = _load_module()
    target = tmp_path / "target.wav"
    sf.write(target, np.zeros(3200, dtype=np.float32), 16000)
    manifest = tmp_path / "inline.jsonl"
    manifest.write_text(
        json.dumps({"id": "inline", "text": "這是測試。", "audio": str(target)}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(hop_length=160, sample_rate=16000, chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            assert kwargs["force_length_steps"] == 10
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "forced_length",
            }

    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.duration_variant = ["forced-fixed"]
    records, _ = module.run_evaluation(args, model=FakeModel())

    assert len(records) == 1
    assert records[0]["target_latent_steps"] == 10
    assert records[0]["duration_variant"] == "forced-fixed"


def test_evaluate_stability_smoke_with_fake_model_outputs(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n", encoding="utf-8")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            assert return_info is True
            assert target_text == "這是測試。"
            assert kwargs["stop_threshold"] == 0.65
            assert kwargs["duration_stop_guidance"] == "off"
            assert kwargs["remaining_guidance_strength"] == 0.0
            assert kwargs["remaining_stop_threshold"] == 0.5
            audio = torch.full((3200,), 0.05)
            info = {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "duration_pred_steps": 9.5,
                "duration_speech_units": 4,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_step": 10,
                "stop_probs": [0.1, 0.8],
                "retry_count": 0,
                "selected_retry_candidate_length": 10,
                "stop_reason": "stop_hysteresis",
                "stop_raw_step": 8,
                "stop_selected_step": 10,
                "duration_prior_lower": 7,
                "duration_prior_median": 9,
                "duration_prior_upper": 12,
                "blocked_early_stop_count": 2,
                "duration_guidance_bias": 0.5,
                "duration_prior_relative_position": 0.6,
            }
            return audio, info

    records, summary = module.run_evaluation(
        _args(tmp_path, manifest),
        model=FakeModel(),
        asr_backend=lambda _path: "這是測試。",
        speaker_backend=lambda _path: torch.tensor([1.0, 0.0]),
    )

    assert len(records) == 2
    assert all(record["cer"] == 0.0 for record in records)
    assert all(record["generated_latent_steps"] == 10 for record in records)
    assert all(record["duration_pred_steps"] == 9.5 for record in records)
    assert all(record["duration_speech_units"] == 4 for record in records)
    assert all(record["stop_raw_step"] == [8] for record in records)
    assert all(record["stop_selected_step"] == [10] for record in records)
    assert all(record["duration_prior_lower"] == [7] for record in records)
    assert all(record["blocked_early_stop_count"] == 2 for record in records)
    assert all(len(record["output_wav_sha256"]) == 64 for record in records)
    assert all(record["pairwise_speaker_similarity_same_text"] == 1.0 for record in records)
    assert summary["normal_cer_mean"] == 0.0
    assert summary["wer_mean_by_duration_variant"]["normal"] == 0.0
    assert summary["asr_outlier_rate_by_duration_variant"]["normal"] == 0.0
    assert summary["output_rms_cv"] == 0.0
    assert (tmp_path / "evaluation" / "samples.jsonl").exists()
    assert (tmp_path / "evaluation" / "summary.json").exists()


def test_oracle_duration_uses_audio_vae_metadata_when_encoder_helper_is_absent(tmp_path):
    module = _load_module()
    wav = tmp_path / "target.wav"
    sf.write(wav, np.zeros(3200, dtype=np.float32), 16000)

    model = SimpleNamespace(
        patch_size=2,
        audio_vae=SimpleNamespace(hop_length=160, sample_rate=16000),
    )

    assert module.compute_target_latent_steps(model, str(wav)) == 10


def test_stop_progress_overrides_are_applied_and_recorded(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)
        stop_progress_scale = torch.nn.Parameter(torch.zeros(()))
        stop_progress_bias = torch.nn.Parameter(torch.zeros(()))

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.stop_progress_scale = 4.0
    args.stop_progress_bias = -1.5
    _, summary = module.run_evaluation(args, model=FakeModel())

    assert summary["evaluation_contract"]["stop_progress_scale"] == 4.0
    assert summary["evaluation_contract"]["stop_progress_bias"] == -1.5


def test_speaker_dit_gate_scale_is_applied_and_recorded(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)
        config = SimpleNamespace(speaker_dit_injection_target="all")
        spk_dit_gate = torch.nn.Parameter(torch.atanh(torch.tensor(0.25)))
        spk_res_gate = torch.nn.Parameter(torch.atanh(torch.tensor(0.4)))

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.speaker_dit_gate_scale = 0.5
    args.speaker_res_gate_scale = 0.25
    args.speaker_dit_injection_target = "acoustic"
    _, summary = module.run_evaluation(args, model=FakeModel())

    contract = summary["evaluation_contract"]
    assert contract["speaker_dit_gate_scale"] == 0.5
    assert contract["speaker_dit_effective_gate"] == pytest.approx(0.125)
    assert contract["speaker_res_gate_scale"] == 0.25
    assert contract["speaker_res_effective_gate"] == pytest.approx(0.1)
    assert contract["speaker_dit_injection_target"] == "acoustic"


def test_speaker_projector_delta_blend_is_applied_and_recorded(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)
        config = SimpleNamespace(speaker_dit_injection_target="all")
        speaker_projector = torch.nn.Linear(2, 2)

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    model = FakeModel()
    with torch.no_grad():
        model.speaker_projector.weight.fill_(3.0)
        model.speaker_projector.bias.fill_(5.0)
    baseline = tmp_path / "speaker_projector.pt"
    torch.save(
        {
            "speaker_projector.weight": torch.ones(2, 2),
            "speaker_projector.bias": torch.ones(2),
        },
        baseline,
    )
    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.speaker_projector_baseline_state = str(baseline)
    args.speaker_projector_blend_alpha = 0.25

    _, summary = module.run_evaluation(args, model=model)

    assert torch.allclose(model.speaker_projector.weight, torch.full((2, 2), 1.5))
    assert torch.allclose(model.speaker_projector.bias, torch.full((2,), 2.0))
    contract = summary["evaluation_contract"]
    assert contract["speaker_projector_blend_alpha"] == 0.25
    assert contract["speaker_projector_baseline_sha256"] == module.hashlib.sha256(
        baseline.read_bytes()
    ).hexdigest()


def test_res_to_dit_delta_blend_is_applied_and_recorded(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "test"}) + "\n")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)
        config = SimpleNamespace(speaker_dit_injection_target="all")
        res_to_dit_proj = torch.nn.Linear(2, 2)

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    model = FakeModel()
    with torch.no_grad():
        model.res_to_dit_proj.weight.fill_(5.0)
        model.res_to_dit_proj.bias.fill_(3.0)
    baseline = tmp_path / "res_to_dit_proj.pt"
    torch.save(
        {
            "res_to_dit_proj.weight": torch.ones(2, 2),
            "res_to_dit_proj.bias": torch.ones(2),
        },
        baseline,
    )
    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.res_to_dit_baseline_state = str(baseline)
    args.res_to_dit_blend_alpha = 0.25

    _, summary = module.run_evaluation(args, model=model)

    assert torch.allclose(model.res_to_dit_proj.weight, torch.full((2, 2), 2.0))
    assert torch.allclose(model.res_to_dit_proj.bias, torch.full((2,), 1.5))
    contract = summary["evaluation_contract"]
    assert contract["res_to_dit_blend_alpha"] == 0.25
    assert contract["res_to_dit_baseline_sha256"] == module.hashlib.sha256(
        baseline.read_bytes()
    ).hexdigest()


def test_normal_only_keeps_target_duration_diagnostics_without_oracle_variants(tmp_path):
    module = _load_module()
    manifest = tmp_path / "texts.jsonl"
    manifest.write_text(json.dumps({"id": "short", "text": "這是測試。"}, ensure_ascii=False) + "\n")
    target = tmp_path / "target.wav"
    sf.write(target, np.zeros(3200, dtype=np.float32), 16000)
    target_manifest = tmp_path / "targets.jsonl"
    target_manifest.write_text(json.dumps({"id": "short", "audio": str(target)}) + "\n")

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(hop_length=160, sample_rate=16000, chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            return torch.zeros(3200), {
                "generated_steps": 10,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    args = _args(tmp_path, manifest)
    args.target_audio_manifest = str(target_manifest)
    args.target_chars_per_sec = 20.0
    args.normal_only = True
    records, summary = module.run_evaluation(args, model=FakeModel())

    assert {record["duration_variant"] for record in records} == {"normal"}
    assert records[0]["target_latent_steps"] == 10
    assert summary["early_stop_rate"] == 0.0
    assert summary["overrun_rate"] == 0.0
    assert records[0]["pace_target_latent_steps"] == 10
    assert records[0]["target_audio_chars_per_sec"] == 20.0
    assert summary["pace_early_stop_rate"] == 0.0
    assert summary["pace_overrun_rate"] == 0.0
    assert summary["target_audio_chars_per_sec_median"] == 20.0


def test_raw_reference_eval_compares_different_references_and_reports_leakage(tmp_path):
    module = _load_module()
    manifest = tmp_path / "raw_refs.jsonl"
    rows = [
        {
            "id": "same-target",
            "text": "目標內容。",
            "reference_wav": "ref_a.wav",
            "reference_id": "ref-a",
            "reference_text": "參考內容。",
        },
        {
            "id": "same-target",
            "text": "目標內容。",
            "reference_wav": "ref_b.wav",
            "reference_id": "ref-b",
            "reference_text": "參考內容。",
        },
    ]
    manifest.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    seen_references = []

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            assert return_info is True
            seen_references.append(kwargs["reference_wav_path"])
            return torch.full((1600,), 0.05), {
                "generated_steps": 5,
                "context_len": 0,
                "target_text_length": 5,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    speaker_calls = []

    def speaker_backend(path):
        speaker_calls.append(path)
        return torch.tensor([1.0, 0.0])

    args = _args(tmp_path, manifest)
    args.mode = "raw-reference-tokens"
    args.num_seeds = 1
    records, summary = module.run_evaluation(
        args,
        model=FakeModel(),
        asr_backend=lambda _path: "參考內容。",
        speaker_backend=speaker_backend,
    )

    assert seen_references == ["ref_a.wav", "ref_b.wav"]
    assert speaker_calls.count("ref_a.wav") == 1
    assert speaker_calls.count("ref_b.wav") == 1
    assert all(record["content_leakage"] is True for record in records)
    assert all(record["pairwise_speaker_similarity_across_references"] == 1.0 for record in records)
    assert summary["content_leakage_rate"] == 1.0
    assert summary["speaker_pairwise_across_references_median"] == 1.0


def test_chunked_evaluation_can_use_continuation_context(tmp_path):
    module = _load_module()
    manifest = tmp_path / "long.jsonl"
    manifest.write_text(
        json.dumps({"id": "long", "text": "第一段。第二段。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    calls = []

    class FakeModel:
        sample_rate = 16000
        patch_size = 2
        audio_vae = SimpleNamespace(chunk_size=160, decode_chunk_size=160)

        def generate(self, target_text, return_info=False, **kwargs):
            captured = {"target_text": target_text, **kwargs}
            if kwargs.get("prompt_wav_path"):
                captured["prompt_frames"] = sf.info(kwargs["prompt_wav_path"]).frames
            calls.append(captured)
            return torch.ones(1600), {
                "generated_steps": 5,
                "context_len": 0,
                "target_text_length": 4,
                "min_len": kwargs["min_len"],
                "max_len": kwargs["max_len"],
                "stop_reason": "stop_hysteresis",
            }

    args = _args(tmp_path, manifest)
    args.num_seeds = 1
    args.chunked_long_form = True
    args.chunk_chars = 4
    args.chunk_pause_sec = 0.0
    args.chunk_edge_fade_ms = 10.0
    args.continuation_context_sec = 0.05
    args.duration_stop_guidance = "constant"
    records, summary = module.run_evaluation(
        args,
        model=FakeModel(),
        asr_backend=None,
        speaker_backend=None,
    )

    assert [call["target_text"] for call in calls] == ["第一段。", "第二段。"]
    assert [call["generation_seed"] for call in calls] == [10, 10]
    assert all(call["duration_stop_guidance"] == "constant" for call in calls)
    assert calls[1]["prompt_text"] == "第一段。"
    assert calls[1]["prompt_frames"] == 800 + int(0.35 * 16000)
    assert records[0]["chunk_pace_cv"] == 0.0
    assert records[0]["chunk_rms_cv"] == 0.0
    assert summary["first_to_last_chunk_pace_abs_delta_p95"] == 0.0
    assert summary["boundary_sample_jump_p95_max"] == 0.0
    assert summary["evaluation_contract"]["chunk_edge_fade_ms"] == 10.0
    assert summary["evaluation_contract"]["continuation_context_sec"] == 0.05
    assert summary["evaluation_contract"]["chunk_chars"] == 4


def test_long_text_split_does_not_duplicate_unpunctuated_tail():
    module = _load_module()

    chunks = module._split_long_text("第一句。最後一段沒有句號", max_chars=8, min_chars=4)

    assert "".join(chunks) == "第一句。最後一段沒有句號"
    assert chunks.count("最後一段沒有句號") == 1


def test_long_text_split_preserves_soft_punctuation_and_minimum_length():
    module = _load_module()
    text = "這是一個很長的句子，接著還有另一個片段，最後結束。"

    chunks = module._split_long_text(text, max_chars=14, min_chars=8)

    assert "".join(chunks) == text
    assert all(len(chunk) >= 8 for chunk in chunks[:-1])
    assert chunks[-1] == "最後結束。"
    assert any(chunk.endswith("，") for chunk in chunks[:-1])


def test_speaker_backend_loads_ecapa_once(monkeypatch, tmp_path):
    module = _load_module()
    loads = []

    class FakeEncoderClassifier:
        @classmethod
        def from_hparams(cls, *args, **kwargs):
            instance = cls()
            loads.append(instance)
            return instance

    fake_speaker = types.ModuleType("speechbrain.inference.speaker")
    fake_speaker.EncoderClassifier = FakeEncoderClassifier
    monkeypatch.setitem(sys.modules, "speechbrain.inference.speaker", fake_speaker)
    seen = []

    def fake_embedding(_path, **kwargs):
        seen.append(kwargs)
        return torch.ones(2)

    monkeypatch.setattr(module, "speaker_embedding_from_wav", fake_embedding)
    args = _args(tmp_path, tmp_path / "unused.jsonl")
    args.speaker_encoder_backend = "ecapa"
    args.speaker_encoder = "fake-ecapa"

    backend = module.build_speaker_backend(args)
    backend("one.wav")
    backend("two.wav")
    backend.encode_reference("reference.wav")

    assert len(loads) == 1
    assert [entry["classifier"] for entry in seen] == [loads[0], loads[0], loads[0]]
    assert [entry["include_full"] for entry in seen] == [False, False, True]


def test_whisper_backend_loads_model_once(monkeypatch, tmp_path):
    module = _load_module()
    loads = {"processor": 0, "model": 0}

    class FakeProcessor:
        feature_extractor = SimpleNamespace(sampling_rate=16000)

        @classmethod
        def from_pretrained(cls, _path):
            loads["processor"] += 1
            return cls()

        def __call__(self, audio, **_kwargs):
            return SimpleNamespace(
                input_features=torch.as_tensor(audio).reshape(1, 1, -1),
                attention_mask=torch.ones(1, 1, dtype=torch.long),
            )

        def batch_decode(self, _ids, **_kwargs):
            return ["辨識結果"]

    class FakeModel:
        @classmethod
        def from_pretrained(cls, _path, **_kwargs):
            loads["model"] += 1
            return cls()

        def eval(self):
            return self

        def to(self, _device):
            return self

        def generate(self, _features, **_kwargs):
            return torch.ones(1, 1, dtype=torch.long)

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.WhisperProcessor = FakeProcessor
    fake_transformers.WhisperForConditionalGeneration = FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    for name in ("one.wav", "two.wav"):
        sf.write(tmp_path / name, np.zeros(1600, dtype=np.float32), 16000)
    args = _args(tmp_path, tmp_path / "unused.jsonl")
    args.asr_backend = "whisper"
    args.asr_model = "fake-asr"

    backend = module.build_asr_backend(args)

    assert backend(str(tmp_path / "one.wav")) == "辨識結果"
    assert backend(str(tmp_path / "two.wav")) == "辨識結果"
    assert loads == {"processor": 1, "model": 1}
