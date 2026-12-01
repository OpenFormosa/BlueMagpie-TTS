import importlib.util
import sys

import numpy as np
import pytest
import torch


def _load_generate_tts_module():
    spec = importlib.util.spec_from_file_location("generate_tts_cli", "scripts/generate_tts.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_scale_speaker_residual_gate_scales_effective_value():
    mod = _load_generate_tts_module()

    class FakeModel:
        spk_res_gate = torch.nn.Parameter(torch.atanh(torch.tensor(0.25)))

    model = FakeModel()
    effective = mod.scale_speaker_residual_gate(model, 0.125)

    assert effective == pytest.approx(0.03125)
    assert torch.tanh(model.spk_res_gate).item() == pytest.approx(0.03125)


@pytest.mark.parametrize("scale", [-0.1, 1.1, float("nan")])
def test_scale_speaker_residual_gate_rejects_invalid_values(scale):
    mod = _load_generate_tts_module()

    class FakeModel:
        spk_res_gate = torch.nn.Parameter(torch.tensor(0.0))

    with pytest.raises(ValueError, match="finite and in"):
        mod.scale_speaker_residual_gate(FakeModel(), scale)


def _load_generate_two_mode_examples_module():
    spec = importlib.util.spec_from_file_location("generate_two_mode_examples", "scripts/generate_two_mode_examples.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_speaker_reference_cli_defaults_to_production_speaker_embedding(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seen = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            seen.update(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seen["target_text"] == "這是測試。"
    torch.testing.assert_close(seen["speaker_centroid"], torch.ones(4))
    assert "reference_wav_path" not in seen
    assert seen["retry_badcase"] is True
    assert seen["retry_badcase_max_times"] == 5
    assert seen["retry_badcase_ratio_threshold"] == 6.0
    assert seen["remaining_guidance_strength"] == 0.0
    assert seen["remaining_stop_threshold"] == 0.5


def test_generate_tts_cli_can_disable_badcase_retry(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seen = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            seen.update(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--no-retry-badcase",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seen["retry_badcase"] is False


def test_generate_tts_cli_normalizes_target_punctuation(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seen = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            seen.update(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--reference-audio-conditioning",
            "tokens",
            "--text",
            "這是測試!!!",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seen["target_text"] == "這是測試！"


def test_speaker_reference_cli_passes_windowed_embedding_args(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seen = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            return torch.zeros(160, dtype=torch.float32)

    def fake_embedding(*args, **kwargs):
        seen.update(kwargs)
        return torch.ones(4)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", fake_embedding)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--reference-audio-conditioning",
            "speaker-embedding",
            "--speaker-reference-window-sec",
            "3",
            "--speaker-reference-hop-sec",
            "1.5",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seen["window_sec"] == 3.0
    assert seen["hop_sec"] == 1.5


def test_speaker_reference_cli_can_use_speaker_embedding_legacy_backend(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seen = {}
    seen_embedding = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            seen.update(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(
        mod,
        "speaker_embedding_from_wav",
        lambda *args, **kwargs: seen_embedding.update(kwargs) or torch.ones(4),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--reference-audio-conditioning",
            "speaker-embedding",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seen["target_text"] == "這是測試。"
    torch.testing.assert_close(seen["speaker_centroid"], torch.ones(4))
    assert "reference_wav_path" not in seen
    assert seen_embedding["model_id"] == "speechbrain/spkrec-ecapa-voxceleb"
    assert seen["retry_badcase"] is True


def test_speaker_reference_cli_chunks_with_same_reference_wav(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--reference-audio-conditioning",
            "tokens",
            "--text",
            "第一段。第二段。",
            "--chunk-chars",
            "4",
            "--chunk-pause-sec",
            "0",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert [call["target_text"] for call in calls] == ["第一段。", "第二段。"]
    assert all(call["reference_wav_path"] == "speaker.wav" for call in calls)
    assert all("speaker_centroid" not in call for call in calls)


def test_generate_tts_cli_fixed_chunk_seed_reuses_seed(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seeds = []
    calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(mod, "set_generation_seed", lambda seed: seeds.append(seed))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "第一段。第二段。",
            "--chunk-chars",
            "4",
            "--chunk-pause-sec",
            "0",
            "--seed",
            "123",
            "--fixed-chunk-seed",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seeds == [123, 123]
    assert [call["generation_seed"] for call in calls] == [123, 123]


def test_generate_tts_cli_uses_random_request_seed_across_default_chunks(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    seeds = []
    calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(mod, "set_generation_seed", lambda seed: seeds.append(seed))
    monkeypatch.setattr(mod.secrets, "randbelow", lambda upper: 456)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "第一段。第二段。",
            "--chunk-chars",
            "4",
            "--chunk-pause-sec",
            "0",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert seeds == [456, 456]
    assert [call["generation_seed"] for call in calls] == [456, 456]


def test_speaker_embedding_is_extracted_once_for_multi_chunk_request(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    calls = []
    embedding_calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(
        mod,
        "speaker_embedding_from_wav",
        lambda *args, **kwargs: embedding_calls.append((args, kwargs)) or torch.ones(4),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "第一段。第二段。",
            "--chunk-chars",
            "4",
            "--chunk-pause-sec",
            "0",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert len(embedding_calls) == 1
    assert len(calls) == 2
    assert all(torch.equal(call["speaker_centroid"], torch.ones(4)) for call in calls)


def test_chunk_continuation_reuses_generated_tail_as_prompt(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            captured = dict(kwargs)
            prompt_path = captured.get("prompt_wav_path")
            if prompt_path:
                captured["prompt_frames"] = mod.sf.info(prompt_path).frames
            calls.append(captured)
            return torch.full((1600,), float(len(calls)), dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "第一段。第二段。",
            "--chunk-chars",
            "4",
            "--continuation-context-sec",
            "0.05",
            "--chunk-pause-sec",
            "0",
            "--no-punctuation-aware-pause",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    assert "prompt_wav_path" not in calls[0]
    assert calls[1]["prompt_text"] == "第一段。"
    assert calls[1]["prompt_frames"] == 800
    assert torch.equal(calls[0]["speaker_centroid"], calls[1]["speaker_centroid"])


def test_chunk_rms_matching_does_not_change_continuation_prompt(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    calls = []
    levels = [0.1, 0.01, 0.02]

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            captured = dict(kwargs)
            prompt_path = captured.get("prompt_wav_path")
            if prompt_path:
                prompt_audio, _ = mod.sf.read(prompt_path, dtype="float32")
                captured["prompt_rms"] = float(np.sqrt(np.mean(np.square(prompt_audio))))
            calls.append(captured)
            return torch.full((1600,), levels[len(calls) - 1], dtype=torch.float32)

    output_path = tmp_path / "out.wav"
    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "第一段。第二段。第三段。",
            "--chunk-chars",
            "4",
            "--continuation-context-sec",
            "0.05",
            "--chunk-pause-sec",
            "0",
            "--no-punctuation-aware-pause",
            "--chunk-rms-match-db",
            "4",
            "--min-rms",
            "0",
            "--out",
            str(output_path),
        ],
    )

    mod.main()

    assert len(calls) == 3
    assert abs(calls[2]["prompt_rms"] - levels[1]) < 1e-5
    output, _ = mod.sf.read(output_path, dtype="float32")
    max_gain = 10.0 ** (4.0 / 20.0)
    assert abs(float(np.sqrt(np.mean(np.square(output[1600:3200])))) - levels[1] * max_gain) < 2e-5


def test_chunking_preserves_hard_split_punctuation_and_minimum_length():
    mod = _load_generate_tts_module()
    text = "這是一個很長的句子，接著還有另一個片段，最後結束。"

    chunks = mod.split_text_for_tts(text, max_chars=14, min_chunk_chars=8)

    assert "".join(chunks) == text
    assert all(len(chunk) >= 8 for chunk in chunks[:-1])
    assert chunks[-1] == "最後結束。"  # the original sentence unit itself is shorter
    assert any(chunk.endswith("，") for chunk in chunks[:-1])


def test_hard_split_redistributes_exact_two_minimum_chunks():
    mod = _load_generate_tts_module()

    chunks = mod._hard_split_text("abcdefghijklmnopqrstuvwx", max_chars=20, min_chunk_chars=12)

    assert chunks == ["abcdefghijkl", "mnopqrstuvwx"]


def test_crossfade_has_stable_output_length_without_pause():
    mod = _load_generate_tts_module()
    first = np.ones(100, dtype=np.float32)
    second = -np.ones(100, dtype=np.float32)

    joined = mod.join_audio_chunks([first, second], [0], crossfade_samples=20)

    assert joined.shape == (180,)
    assert np.isfinite(joined).all()


def test_long_text_target_cps_minimum_is_reachable_under_user_max_len():
    from bluemagpie.model import _generation_retry_limits

    mod = _load_generate_tts_module()
    text = "這是一段需要維持均衡語速的長文本。" * 8
    effective_min = mod.target_cps_min_len(text, target_cps=4.0, step_sec=0.04, base_min_len=2)
    generation_max, retry_threshold = _generation_retry_limits(
        target_text_length=120,
        min_len=effective_min,
        max_len=2000,
        retry_badcase_ratio_threshold=1.25,
    )

    assert generation_max == 2000
    assert generation_max >= effective_min + 2
    assert retry_threshold >= effective_min + 2


def test_target_cps_minimum_accounts_for_stop_hysteresis():
    mod = _load_generate_tts_module()
    text = "abcdefgh"

    one_hit = mod.target_cps_min_len(text, 4.0, 0.04, 2, stop_consecutive=1)
    two_hits = mod.target_cps_min_len(text, 4.0, 0.04, 2, stop_consecutive=2)

    assert two_hits == one_hit - 1


def test_speaker_reference_cli_applies_loudness_floor(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    written = {}

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            return torch.full((1600,), 0.01, dtype=torch.float32)

    def fake_write(path, wav, sample_rate):
        written["path"] = path
        written["wav"] = np.asarray(wav, dtype=np.float32)
        written["sample_rate"] = sample_rate

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4))
    monkeypatch.setattr(mod.sf, "write", fake_write)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            "speaker.wav",
            "--text",
            "這是測試。",
            "--min-rms",
            "0.07",
            "--max-gain",
            "10",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    mod.main()

    rms = float(np.sqrt(np.mean(np.square(written["wav"], dtype=np.float64))))
    assert abs(rms - 0.07) < 1e-5
    assert written["sample_rate"] == 16000


def test_prompt_only_cli_is_not_a_release_mode(monkeypatch, tmp_path):
    mod = _load_generate_tts_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_tts.py",
            "--checkpoint",
            "ckpt",
            "--mode",
            "prompt-only",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "out.wav"),
        ],
    )

    with pytest.raises(SystemExit) as excinfo:
        mod.parse_args()
    assert excinfo.value.code == 2


def test_two_mode_example_generator_does_not_use_prompt_only(monkeypatch, tmp_path):
    mod = _load_generate_two_mode_examples_module()
    calls = []

    class FakeModel:
        sample_rate = 16000

        def generate(self, **kwargs):
            calls.append(kwargs)
            return torch.zeros(160, dtype=torch.float32)

    monkeypatch.setattr(mod.BlueMagpieModel, "from_local", staticmethod(lambda *args, **kwargs: FakeModel()))
    monkeypatch.setattr(mod.torch, "load", lambda *args, **kwargs: {"speaker_demo": torch.ones(4)})
    monkeypatch.setattr(mod, "speaker_embedding_from_wav", lambda *args, **kwargs: torch.ones(4) * 2)
    monkeypatch.setattr(mod.sf, "write", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_two_mode_examples.py",
            "--checkpoint",
            "ckpt",
            "--out-dir",
            str(tmp_path / "examples"),
            "--speaker-centroids",
            "centroids.pt",
            "--speaker-id",
            "speaker_demo",
            "--reference-wav",
            "speaker.wav",
            "--speaker-prompt",
            "ignored prompt",
        ],
    )

    mod.main()

    assert len(calls) == 6
    assert sum(
        isinstance(call.get("speaker_centroid"), torch.Tensor)
        and torch.equal(call["speaker_centroid"], torch.ones(4))
        for call in calls
    ) == 3
    assert sum(
        isinstance(call.get("speaker_centroid"), torch.Tensor)
        and torch.equal(call["speaker_centroid"], torch.ones(4) * 2)
        for call in calls
    ) == 3
    assert sum(call.get("reference_wav_path") == "speaker.wav" for call in calls) == 0
    assert all("speaker_prompt" not in call for call in calls)
