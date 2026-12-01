"""Backward-compatible alias: WSOLA now lives in ``bluemagpie.audio_wsola``.

It is pure numpy, so the torch path can use it without installing MLX.
"""

from bluemagpie.audio_wsola import *  # noqa: F401,F403
from bluemagpie.audio_wsola import wsola_time_stretch  # noqa: F401
