"""BlueMagpie-TTS: Barbet TSLM on top of VoxCPM2's acoustic stack."""

from .adapter import ProjectionAdapter
from .centroid import extract_speaker_centroid
from .conditioning import SpeakerProjector, speaker_embedding_from_wav
from .config import AdapterConfig, BlueMagpieConfig
from .duration_prior import (
    DurationPriorBounds,
    DurationStopPolicy,
    QuantileDurationPrior,
    fit_quantile_duration_prior,
    load_duration_prior,
)
from .loading import (
    build_config_from_voxcpm2,
    build_from_pretrained,
    load_voxcpm2_teacher,
    set_training_stage,
)
from .model import BlueMagpieModel, change_speed
from .prompting import format_speaker_prompt_text
from .prompt_transcript import describe_speaker_with_moss_audio, transcribe_prompt_with_moss_audio
from .speaker_verifier import LatentSpeakerVerifier, latent_target_mask
from .text_normalization import count_speech_units, normalize_tts_text
from .tslm import BarbetStepState, BarbetTSLM

__all__ = [
    "AdapterConfig",
    "BlueMagpieConfig",
    "BlueMagpieModel",
    "change_speed",
    "extract_speaker_centroid",
    "DurationPriorBounds",
    "DurationStopPolicy",
    "QuantileDurationPrior",
    "BarbetTSLM",
    "BarbetStepState",
    "ProjectionAdapter",
    "SpeakerProjector",
    "LatentSpeakerVerifier",
    "latent_target_mask",
    "speaker_embedding_from_wav",
    "describe_speaker_with_moss_audio",
    "format_speaker_prompt_text",
    "fit_quantile_duration_prior",
    "load_duration_prior",
    "normalize_tts_text",
    "count_speech_units",
    "transcribe_prompt_with_moss_audio",
    "build_config_from_voxcpm2",
    "build_from_pretrained",
    "load_voxcpm2_teacher",
    "set_training_stage",
]
