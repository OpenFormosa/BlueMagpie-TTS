"""Speed control and checkpoint-key filtering (issues #3 and #6)."""

import numpy as np
import pytest
import torch

from bluemagpie import change_speed
from bluemagpie.model import _TRAINING_ONLY_KEY_PREFIXES, _check_speed

SR = 48000


def _tone(seconds: float = 1.0) -> torch.Tensor:
    t = np.arange(int(SR * seconds)) / SR
    return torch.from_numpy((0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))


@pytest.mark.parametrize("speed", [0.5, 0.8, 1.25, 2.0])
def test_change_speed_scales_duration(speed):
    wav = _tone()
    out = change_speed(wav, speed, SR)
    assert out.shape == (round(wav.numel() / speed),)
    assert torch.isfinite(out).all()


def test_change_speed_keeps_batch_dim_and_identity():
    wav = _tone().reshape(1, -1)
    assert change_speed(wav, 0.8, SR).shape[0] == 1
    assert change_speed(wav, 1.0, SR) is wav


@pytest.mark.parametrize("speed", [0.3, 2.5])
def test_speed_out_of_range_raises(speed):
    with pytest.raises(ValueError):
        _check_speed(speed)


def test_mlx_pace_alias_still_importable_without_mlx():
    import importlib.util

    if importlib.util.find_spec("mlx") is None:
        # The mlx package __init__ needs MLX; the moved module must not.
        from bluemagpie.pace import match_pace, count_speech_units  # noqa: F401
    else:
        from bluemagpie.mlx.pace import match_pace  # noqa: F401


def test_training_only_keys_are_filtered():
    reported = [
        "stop_context_gate",
        "spk_vox_gate",
        "spk_dit_gate",
        "stop_context_proj.weight",
        "duration_head.0.weight",
        "duration_head.2.bias",
    ]
    assert not [k for k in reported if not k.startswith(_TRAINING_ONLY_KEY_PREFIXES)]
    assert "tslm.embed.weight".startswith(_TRAINING_ONLY_KEY_PREFIXES) is False
