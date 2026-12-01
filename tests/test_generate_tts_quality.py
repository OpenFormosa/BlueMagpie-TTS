import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "generate_tts_quality", "scripts/generate_tts_quality.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_quality_generator_promotes_selected_candidate_and_applies_loudness(tmp_path):
    module = _load_module()
    reference = tmp_path / "reference.wav"
    sf.write(reference, np.full(48000, 0.05, dtype=np.float32), 16000)
    output = tmp_path / "selected.wav"
    candidate_dir = tmp_path / "candidates"
    args = module.parse_args(
        [
            "--checkpoint",
            "fake-checkpoint",
            "--text",
            "這是測試。",
            "--out",
            str(output),
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            str(reference),
            "--asr-backend",
            "command",
            "--asr-command",
            "fake-asr {wav}",
            "--candidate-dir",
            str(candidate_dir),
            "--candidates",
            "5",
            "--seed",
            "100",
        ]
    )

    def fake_evaluator(eval_args):
        assert eval_args.num_seeds == 5
        assert eval_args.candidate_rerank == "asr-speaker"
        candidate = Path(eval_args.output_dir) / "candidate.wav"
        sf.write(candidate, np.full(1600, 0.02, dtype=np.float32), 16000)
        return [
            {
                "candidate_selected": True,
                "duration_variant": "normal",
                "output_wav_path": str(candidate),
                "seed": 102,
                "cer": 0.0,
                "wer": 0.0,
                "speaker_similarity_to_reference": 0.8,
                "chars_per_sec": 4.0,
                "stop_reason": "stop_hysteresis",
            }
        ], {"selected_normal_cer_mean": 0.0}

    metadata = module.run_quality_generation(args, evaluator=fake_evaluator)
    wav, sample_rate = sf.read(output, dtype="float32")
    written_metadata = json.loads(Path(str(output) + ".json").read_text(encoding="utf-8"))

    assert sample_rate == 16000
    assert np.sqrt(np.mean(np.square(wav))) >= 0.059
    assert metadata["selected_seed"] == 102
    assert written_metadata["selected_speaker_similarity"] == 0.8


def test_quality_generator_rejects_boundary_fallback_by_default(tmp_path):
    module = _load_module()
    reference = tmp_path / "reference.wav"
    sf.write(reference, np.full(48000, 0.05, dtype=np.float32), 16000)
    args = module.parse_args(
        [
            "--checkpoint",
            "fake-checkpoint",
            "--text",
            "這是測試。",
            "--out",
            str(tmp_path / "selected.wav"),
            "--mode",
            "speaker-reference-audio-only",
            "--speaker-reference-wav",
            str(reference),
            "--asr-backend",
            "command",
            "--asr-command",
            "fake-asr {wav}",
        ]
    )

    def fake_evaluator(eval_args):
        candidate = Path(eval_args.output_dir) / "candidate.wav"
        sf.write(candidate, np.full(1600, 0.02, dtype=np.float32), 16000)
        return [
            {
                "candidate_selected": True,
                "duration_variant": "normal",
                "output_wav_path": str(candidate),
                "seed": 1,
            }
        ], {"selected_boundary_fallback_count": 1}

    with pytest.raises(RuntimeError, match="no candidate passed"):
        module.run_quality_generation(args, evaluator=fake_evaluator)
