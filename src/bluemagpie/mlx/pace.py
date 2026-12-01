"""Backward-compatible alias: pace control now lives in ``bluemagpie.pace``.

It is pure numpy, so the torch path can use it without installing MLX.
"""

from bluemagpie.pace import *  # noqa: F401,F403
from bluemagpie.pace import (  # noqa: F401
    MIN_PACE_SPEED,
    TARGET_CPS,
    count_speech_units,
    match_pace,
    target_pace_speed,
)
