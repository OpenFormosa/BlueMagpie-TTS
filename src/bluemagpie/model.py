"""BlueMagpie-TTS hybrid model.

Architecture = VoxCPM2 with its Text-Semantic LM (MiniCPM4) swapped for Barbet:

    text tokens ──Barbet.embed_tokens──────────────┐
                                                   ├─ interleave ─> Barbet backbone ─> H_b
    audio latents ─LocEnc─┬─ enc_to_tslm_proj(H_b)─┘                    │
                          └─ enc_to_lm_proj(H_v)──────────┐      tslm_adapter (H_b -> H_v)
                                                          │             │
                                                          │       FSQ (audio positions)
                                                          │             │ enc_outputs (H_v)
                                  fusion_concat_proj(cat) ┴─────────────┤
                                            │                           │
                                       RALM (MiniCPM4 8L)         lm_to_dit_proj
                                            │ res_to_dit_proj           │
                                            └───────── concat ──────────┘
                                                          │ mu (2 prefix tokens)
                                                     LocDiT (CFM)
                                                          │ latent patch
                                                      AudioVAE

Division of labour (matching VoxCPM2's design intent):
- Barbet (TSLM): what to say, prosody planning, pacing, emphasis, control text.
- RALM + LocDiT: fine-grained acoustic detail, kept verbatim from VoxCPM2 so
  pretrained weights load unchanged.
- ``tslm_adapter`` is the explicit bridge between the two incompatible hidden
  spaces; ``enc_to_tslm_proj`` is its input-side counterpart feeding LocEnc
  features into Barbet.

Everything outside the TSLM block mirrors
``voxcpm/model/voxcpm2.py`` (Apache-2.0, Copyright 2026 OpenBMB) so that
VoxCPM2 checkpoints remain loadable.
"""

from __future__ import annotations

import math
import os
import sys
import warnings
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

import librosa
import torch
import torch.nn as nn
from einops import rearrange
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from tqdm import tqdm

from bluemagpie._vendor.voxcpm.model.utils import get_dtype, next_and_close, pick_runtime_dtype, resolve_runtime_device
from bluemagpie._vendor.voxcpm.modules.audiovae import AudioVAEV2
from bluemagpie._vendor.voxcpm.modules.layers import ScalarQuantizationLayer
from bluemagpie._vendor.voxcpm.modules.locdit import UnifiedCFM, VoxCPMLocDiTV2
from bluemagpie._vendor.voxcpm.modules.locenc import VoxCPMLocEnc
from bluemagpie._vendor.voxcpm.modules.minicpm4 import MiniCPMModel

from .adapter import ProjectionAdapter, ZeroInitBottleneckAdapter
from .conditioning import SpeakerProjector
from .config import BlueMagpieConfig
from .duration_prior import DurationStopPolicy, load_duration_prior
from .prompting import format_speaker_prompt_text
from .long_text import punctuation_pause_seconds, split_text_for_tts
from .text_normalization import count_speech_units, normalize_tts_text
from .tslm import BarbetTSLM


DEFAULT_DURATION_STEPS_PER_UNIT = 1.5
# Longer text is synthesized sentence by sentence (issue #10).
DEFAULT_MAX_CHARS = 80


def _pop_target_text(args: tuple, kwargs: dict) -> tuple[str, tuple, dict]:
    kwargs = dict(kwargs)
    if args:
        return args[0], tuple(args[1:]), kwargs
    if "target_text" not in kwargs:
        raise TypeError("generate() missing required argument: 'target_text'")
    return kwargs.pop("target_text"), (), kwargs


def _generation_retry_limits(
    *,
    target_text_length: int,
    min_len: int,
    max_len: int,
    retry_badcase_ratio_threshold: float,
) -> tuple[int, int]:
    """Resolve generation caps without letting badcase retry defeat min_len.

    `retry_badcase_ratio_threshold` is a repetition guard, not a pacing cap.
    When an eval script raises `min_len` to slow long-form TTS, the old
    `target_text_length * ratio + 10` cap could stop generation before the
    requested minimum duration was reachable.
    """

    user_max_len = max(1, int(max_len))
    min_generated_steps = max(0, int(min_len)) + 2
    text_len = max(1, int(target_text_length))
    ratio = max(0.0, float(retry_badcase_ratio_threshold))
    retry_threshold_steps = max(
        int(math.ceil(float(text_len) * ratio)),
        min_generated_steps,
    )
    generation_max_len = user_max_len
    return generation_max_len, retry_threshold_steps


def _stop_hysteresis_update(
    stop_probability: float,
    *,
    threshold: float,
    consecutive_required: int,
    consecutive_hits: int,
    eligible: bool,
) -> tuple[int, bool]:
    """Advance probability-threshold stop hysteresis state."""

    hits = int(consecutive_hits) + 1 if eligible and stop_probability >= threshold else 0
    return hits, hits >= max(1, int(consecutive_required))


def _generation_stop_update(
    stop_probability: float,
    *,
    threshold: float,
    consecutive_required: int,
    consecutive_hits: int,
    eligible: bool,
    generated_steps: int,
    force_length_steps: Optional[int],
) -> tuple[int, bool, Optional[str]]:
    """Resolve one generation stop decision, including exact forced length."""

    if force_length_steps is not None:
        if int(generated_steps) >= int(force_length_steps):
            return 0, True, "forced_length"
        return 0, False, None
    hits, should_stop = _stop_hysteresis_update(
        stop_probability,
        threshold=threshold,
        consecutive_required=consecutive_required,
        consecutive_hits=consecutive_hits,
        eligible=eligible,
    )
    return hits, should_stop, "stop_hysteresis" if should_stop else None


def _duration_guided_stop_update(
    stop_probability: float,
    *,
    policy: DurationStopPolicy,
    threshold: float,
    consecutive_required: int,
    consecutive_hits: int,
    eligible: bool,
    generated_steps: int,
) -> tuple[int, bool, Optional[str], Any]:
    """Apply duration guidance while preserving stop hysteresis in its legal window."""

    decision = policy.apply(stop_probability, generated_steps)
    if decision.force_upper_stop and eligible:
        return 0, True, "duration_upper_bound", decision
    hits, should_stop = _stop_hysteresis_update(
        decision.adjusted_probability,
        threshold=threshold,
        consecutive_required=consecutive_required,
        consecutive_hits=consecutive_hits,
        eligible=eligible and not decision.block_stop,
    )
    return hits, should_stop, "stop_hysteresis" if should_stop else None, decision


def _remaining_guided_stop_probability(
    stop_probability: float,
    *,
    remaining_log_prediction: float,
    strength: float,
    stop_remaining_steps: float,
) -> tuple[float, float]:
    """Bias stop probability using generated-context remaining-step evidence."""

    if float(strength) == 0.0:
        return float(stop_probability), 0.0
    probability = min(max(float(stop_probability), 1.0e-6), 1.0 - 1.0e-6)
    predicted_log = min(max(float(remaining_log_prediction), 0.0), math.log1p(10000.0))
    adjustment = float(strength) * (
        math.log1p(max(0.0, float(stop_remaining_steps))) - predicted_log
    )
    raw_logit = math.log(probability) - math.log1p(-probability)
    guided_probability = 1.0 / (1.0 + math.exp(-min(max(raw_logit + adjustment, -30.0), 30.0)))
    return guided_probability, adjustment


_ZERO_INIT_OPTIONAL_KEYS = (
    "remaining_head.",
    "spk_res_gate",
    "spk_to_res.",
    "stop_progress_scale",
    "stop_progress_bias",
)


def _check_speed(speed: float) -> float:
    from .audio_wsola import WSOLA_MAX_RATE, WSOLA_MIN_RATE

    speed = float(speed)
    if not WSOLA_MIN_RATE <= speed <= WSOLA_MAX_RATE:
        raise ValueError(f"speed must be between {WSOLA_MIN_RATE} and {WSOLA_MAX_RATE}, got {speed}")
    return speed


def change_speed(audio: torch.Tensor, speed: float, sample_rate: int) -> torch.Tensor:
    """Pitch-preserving speed change of a ``[samples]`` or ``[1, samples]`` waveform.

    ``speed < 1`` slows speech down, ``speed > 1`` speeds it up (0.5 to 2.0).
    """
    from .audio_wsola import wsola_time_stretch

    speed = _check_speed(speed)
    if speed == 1.0:
        return audio
    shape = audio.shape
    signal = audio.detach().to(torch.float32).reshape(-1).cpu().numpy()
    out = torch.from_numpy(wsola_time_stretch(signal, rate=speed, sample_rate=int(sample_rate)).copy())
    return out.reshape(1, -1) if len(shape) == 2 else out


class BlueMagpieModel(nn.Module):
    def __init__(
        self,
        config: BlueMagpieConfig,
        tokenizer=None,
        audio_vae: AudioVAEV2 = None,
        device: str | None = None,
    ):
        super().__init__()
        self.config = config
        self.feat_dim = config.feat_dim
        self.patch_size = config.patch_size
        self.device = resolve_runtime_device(device, config.device)
        self.config.device = self.device
        resolved_dtype = pick_runtime_dtype(self.device, self.config.dtype)
        if resolved_dtype != self.config.dtype:
            print(
                f"[bluemagpie] adjusted dtype {self.config.dtype} -> {resolved_dtype} for device {self.device}",
                file=sys.stderr,
            )
            self.config.dtype = resolved_dtype

        vox_lm = config.vox_lm_config
        h_vox = vox_lm.hidden_size

        # ---------------- Text-Semantic LM: Barbet ---------------- #
        barbet_cfg, token_ids = config.resolve_barbet_config()
        self.barbet_config = barbet_cfg
        self.base_lm = BarbetTSLM(barbet_cfg)
        h_barbet = barbet_cfg.hidden_size

        self.text_tokenizer = tokenizer
        self.audio_start_token = token_ids["audio_start"]
        self.audio_end_token = token_ids["audio_end"]
        self.ref_audio_start_token = token_ids["ref_audio_start"]
        self.ref_audio_end_token = token_ids["ref_audio_end"]
        self.spk_token = token_ids["spk"]

        # ---------------- Residual Acoustic LM (VoxCPM2) ---------------- #
        residual_lm_config = vox_lm.model_copy(deep=True)
        residual_lm_config.num_hidden_layers = config.residual_lm_num_layers
        residual_lm_config.vocab_size = 0
        residual_lm_config.no_rope = config.residual_lm_no_rope
        self.residual_lm = MiniCPMModel(residual_lm_config)
        self.residual_lm.setup_cache(1, config.max_length, self.device, get_dtype(self.config.dtype))

        # ---------------- Local Encoder (VoxCPM2) ---------------- #
        encoder_config = vox_lm.model_copy(deep=True)
        encoder_config.hidden_size = config.encoder_config.hidden_dim
        encoder_config.intermediate_size = config.encoder_config.ffn_dim
        encoder_config.num_attention_heads = config.encoder_config.num_heads
        encoder_config.num_hidden_layers = config.encoder_config.num_layers
        encoder_config.kv_channels = config.encoder_config.kv_channels
        encoder_config.vocab_size = 0
        self.feat_encoder = VoxCPMLocEnc(encoder_config, input_dim=config.feat_dim)

        # ---------------- Local DiT (VoxCPM2) ---------------- #
        decoder_config = vox_lm.model_copy(deep=True)
        decoder_config.hidden_size = config.dit_config.hidden_dim
        decoder_config.intermediate_size = config.dit_config.ffn_dim
        decoder_config.num_attention_heads = config.dit_config.num_heads
        decoder_config.num_hidden_layers = config.dit_config.num_layers
        decoder_config.kv_channels = config.dit_config.kv_channels
        decoder_config.vocab_size = 0
        self.feat_decoder = UnifiedCFM(
            in_channels=config.feat_dim,
            cfm_params=config.dit_config.cfm_config,
            estimator=VoxCPMLocDiTV2(decoder_config, in_channels=config.feat_dim),
            mean_mode=config.dit_config.dit_mean_mode,
        )

        # ---------------- VoxCPM2 projections (semantic space H_v) ---------------- #
        self.fsq_layer = ScalarQuantizationLayer(
            h_vox, h_vox, config.scalar_quantization_latent_dim, config.scalar_quantization_scale
        )
        self.enc_to_lm_proj = nn.Linear(config.encoder_config.hidden_dim, h_vox)
        self.lm_to_dit_proj = nn.Linear(h_vox, config.dit_config.hidden_dim)
        self.res_to_dit_proj = nn.Linear(h_vox, config.dit_config.hidden_dim)
        self.fusion_concat_proj = nn.Linear(h_vox * 2, h_vox)

        # Stop Predictor (semantic space)
        self.stop_proj = nn.Linear(h_vox, h_vox)
        self.stop_actn = nn.SiLU()
        self.stop_head = nn.Linear(h_vox, 2, bias=False)
        self.stop_context_proj = nn.Linear(h_vox, h_vox, bias=False)
        nn.init.eye_(self.stop_context_proj.weight)
        self.stop_context_gate = nn.Parameter(torch.zeros(()))
        # A zero-initialized monotonic duration prior for endpoint calibration.
        # The two-class logit difference receives
        #   scale * log((generated_steps + 1) / (speech_units + 1)) + bias.
        # At zero this preserves legacy checkpoint behavior exactly.
        self.stop_progress_scale = nn.Parameter(torch.zeros(()))
        self.stop_progress_bias = nn.Parameter(torch.zeros(()))
        self.stop_loss = nn.CrossEntropyLoss(reduction="none")

        # Duration is predicted from the adapted hidden state at audio_start.
        # It is deliberately advisory: legacy inference does not consume this
        # head unless a caller explicitly requests duration guidance.
        self.duration_head = nn.Sequential(
            nn.Linear(h_vox, h_vox),
            nn.SiLU(),
            nn.Linear(h_vox, 1),
        )
        # Legacy checkpoints do not contain this advisory head. Start them from
        # a stable pace prior instead of a random, hidden-dependent prediction;
        # checkpoints with learned duration weights overwrite this state.
        self.reset_duration_head_to_prior()

        remaining_hidden = max(1, int(config.remaining_head_hidden_dim))
        self.remaining_head = nn.Sequential(
            nn.Linear(h_vox, remaining_hidden),
            nn.SiLU(),
            nn.Linear(remaining_hidden, 1),
        )
        # Zero output keeps missing-key checkpoints inert until this isolated
        # head is trained and guidance is explicitly enabled.
        nn.init.zeros_(self.remaining_head[-1].weight)
        nn.init.zeros_(self.remaining_head[-1].bias)

        # ---------------- Barbet <-> VoxCPM2 bridges (new, trained from scratch) -------- #
        self.enc_to_tslm_proj = nn.Linear(config.encoder_config.hidden_dim, h_barbet)
        self.tslm_adapter = ProjectionAdapter(h_barbet, h_vox, config.adapter_config)

        # This path is active only for prompt-audio continuation. Its output
        # projection starts at zero, so old checkpoints and ordinary TTS retain
        # the accepted parent's behavior until this adapter is trained.
        self.continuation_adapter = ZeroInitBottleneckAdapter(
            h_vox,
            config.continuation_adapter_dim,
            config.adapter_config.rms_norm_eps,
        )
        self.continuation_dit_adapter = ZeroInitBottleneckAdapter(
            config.dit_config.hidden_dim * 2,
            config.continuation_dit_adapter_dim,
            config.adapter_config.rms_norm_eps,
        )

        # ---------------- Speaker conditioning (v1: centroid -> [spk] slot) ------------ #
        self.speaker_embed_dim = config.speaker_embed_dim
        self.speaker_projector = SpeakerProjector(config.speaker_embed_dim, h_barbet)
        self.spk_to_vox = nn.Linear(config.speaker_embed_dim, h_vox)
        self.spk_to_res = nn.Linear(config.speaker_embed_dim, h_vox)
        self.spk_to_dit = nn.Linear(config.speaker_embed_dim, config.dit_config.hidden_dim * 2)
        self.spk_vox_gate = nn.Parameter(torch.zeros(()))
        self.spk_res_gate = nn.Parameter(torch.zeros(()))
        self.spk_dit_gate = nn.Parameter(torch.zeros(()))
        if config.speaker_step_injection_init != "zero":
            raise ValueError(
                "speaker_step_injection_init currently supports only 'zero'; "
                f"got {config.speaker_step_injection_init!r}"
            )

        # ---------------- Audio VAE ---------------- #
        self.audio_vae = audio_vae
        if audio_vae is not None:
            self.chunk_size = audio_vae.chunk_size
            self._decode_chunk_size = getattr(audio_vae, "decode_chunk_size", audio_vae.chunk_size)
            self._encode_sample_rate = audio_vae.sample_rate
            self.sample_rate = getattr(audio_vae, "out_sample_rate", audio_vae.sample_rate)

    @torch.no_grad()
    def reset_duration_head_to_prior(
        self,
        steps_per_unit: float = DEFAULT_DURATION_STEPS_PER_UNIT,
    ) -> None:
        """Reset the duration output projection without disturbing its feature basis."""

        ratio = float(steps_per_unit)
        if ratio <= 0.0 or not math.isfinite(ratio):
            raise ValueError(f"steps_per_unit must be finite and positive, got {steps_per_unit!r}")
        nn.init.zeros_(self.duration_head[-1].weight)
        nn.init.constant_(self.duration_head[-1].bias, math.log(ratio))

    def _dtype(self):
        return get_dtype(self.config.dtype)

    def _runtime_dtype(self) -> torch.dtype:
        """Return the dtype the non-AudioVAE network is currently using."""
        return next(self.parameters()).dtype

    def _runtime_device(self) -> torch.device:
        """Return the device the module is actually placed on.

        Distributed wrappers may move parameters after construction. Keep the
        cached device string in sync so Triton-backed kernels launch on the
        same CUDA device as their inputs.
        """
        device = next(self.parameters()).device
        if device.type == "cuda" and device.index is not None and torch.cuda.current_device() != device.index:
            torch.cuda.set_device(device)
        device_str = str(device)
        if device_str != str(self.device):
            self.device = device_str
            self.config.device = device_str
        return device

    def _inject_speaker(self, combined_embed, speaker_centroids, spk_mask):
        """Add the projected speaker centroid at the [spk] position.

        ``combined_embed``: [B, T, H_b]. ``speaker_centroids``: [B, D] (the
        per-speaker ECAPA centroid). ``spk_mask``: [B, T], 1 only at the [spk]
        slot of samples whose speaker is present (not dropped). Where
        ``spk_mask`` is 0 the slot keeps its [spk] token embedding, which acts
        as the learned null speaker.
        """
        if speaker_centroids is None or spk_mask is None:
            return combined_embed
        dtype = combined_embed.dtype
        spk_vec = self.speaker_projector(speaker_centroids.to(combined_embed.device, dtype=dtype))  # [B, H_b]
        spk_mask = spk_mask.to(combined_embed.device, dtype=dtype)
        return combined_embed + spk_mask.unsqueeze(-1) * spk_vec.unsqueeze(1)

    def _speaker_step_biases(
        self,
        speaker_centroids: Optional[torch.Tensor],
        spk_mask: Optional[torch.Tensor],
        *,
        dtype: torch.dtype,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return gated per-row speaker biases for semantic and DiT paths."""

        if not self.config.speaker_step_injection or speaker_centroids is None or spk_mask is None:
            return None, None
        active = (spk_mask > 0).any(dim=1, keepdim=True)
        module_device = self.spk_vox_gate.device
        centroids = speaker_centroids.to(device=module_device, dtype=dtype)
        active = active.to(device=centroids.device, dtype=dtype)
        vox = torch.tanh(self.spk_vox_gate).to(dtype) * self.spk_to_vox(centroids) * active
        dit = torch.tanh(self.spk_dit_gate).to(dtype) * self.spk_to_dit(centroids) * active
        injection_target = getattr(self.config, "speaker_dit_injection_target", "all")
        if injection_target == "acoustic":
            if dit.shape[-1] % 2:
                raise ValueError("speaker DiT conditioning width must be even for acoustic-only injection")
            semantic_width = dit.shape[-1] // 2
            dit = torch.cat((torch.zeros_like(dit[:, :semantic_width]), dit[:, semantic_width:]), dim=-1)
        elif injection_target != "all":
            raise ValueError(
                "speaker_dit_injection_target must be 'all' or 'acoustic', "
                f"got {injection_target!r}"
            )
        return vox, dit

    def _speaker_residual_bias(
        self,
        speaker_centroids: Optional[torch.Tensor],
        spk_mask: Optional[torch.Tensor],
        *,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        """Return an isolated speaker bias for the acoustic residual branch."""

        if not self.config.speaker_step_injection or speaker_centroids is None or spk_mask is None:
            return None
        active = (spk_mask > 0).any(dim=1, keepdim=True)
        centroids = speaker_centroids.to(device=self.spk_res_gate.device, dtype=dtype)
        active = active.to(device=centroids.device, dtype=dtype)
        return torch.tanh(self.spk_res_gate).to(dtype) * self.spk_to_res(centroids) * active

    @staticmethod
    def _apply_row_adapter(
        adapter: nn.Module,
        hidden: torch.Tensor,
        continuation_present: Optional[torch.Tensor] = None,
        position_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply an isolated residual path only to continuation rows/positions."""

        if continuation_present is None:
            return hidden
        active = continuation_present.to(device=hidden.device, dtype=torch.bool).reshape(-1)
        if active.numel() != hidden.shape[0]:
            raise ValueError(
                "continuation_present batch size does not match hidden states: "
                f"{active.numel()} != {hidden.shape[0]}"
            )
        adapter_trainable = torch.is_grad_enabled() and any(
            parameter.requires_grad for parameter in adapter.parameters()
        )
        if not bool(active.any()) and not adapter_trainable:
            return hidden

        delta = adapter(hidden)
        if hidden.dim() == 2:
            mask = active.to(dtype=hidden.dtype).unsqueeze(-1)
            if position_mask is not None:
                mask = mask * position_mask.to(
                    device=hidden.device,
                    dtype=hidden.dtype,
                ).reshape(-1, 1)
        elif hidden.dim() == 3:
            mask = active.to(dtype=hidden.dtype).reshape(-1, 1, 1)
            if position_mask is not None:
                mask = mask * position_mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
        else:
            raise ValueError(f"continuation adapter expects rank-2 or rank-3 hidden states, got {hidden.dim()}")
        return hidden + delta.to(dtype=hidden.dtype) * mask

    def _apply_continuation_adapter(
        self,
        hidden: torch.Tensor,
        continuation_present: Optional[torch.Tensor] = None,
        position_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._apply_row_adapter(
            self.continuation_adapter,
            hidden,
            continuation_present,
            position_mask,
        )

    def _apply_continuation_dit_adapter(
        self,
        hidden: torch.Tensor,
        continuation_present: Optional[torch.Tensor] = None,
        position_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self._apply_row_adapter(
            self.continuation_dit_adapter,
            hidden,
            continuation_present,
            position_mask,
        )

    @staticmethod
    def _add_step_bias(
        hidden: torch.Tensor,
        bias: Optional[torch.Tensor],
        position_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if bias is None:
            return hidden
        if hidden.dim() == 2:
            return hidden + bias.to(device=hidden.device, dtype=hidden.dtype)
        expanded = bias.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(1)
        if position_mask is not None:
            expanded = expanded * position_mask.to(hidden.device, hidden.dtype).unsqueeze(-1)
        return hidden + expanded

    def _stop_context_enabled(self) -> bool:
        gate_nonzero = bool(torch.count_nonzero(self.stop_context_gate.detach()).item())
        return gate_nonzero or (torch.is_grad_enabled() and self.stop_context_gate.requires_grad)

    def _stop_context_hidden(
        self,
        semantic_hidden: torch.Tensor,
        residual_hidden: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Fuse acoustic-history context into stop prediction behind a zero gate."""

        if residual_hidden is None or not self._stop_context_enabled():
            return semantic_hidden
        context = self.stop_context_proj(
            residual_hidden.to(device=semantic_hidden.device, dtype=semantic_hidden.dtype)
        )
        gate = torch.tanh(self.stop_context_gate).to(
            device=semantic_hidden.device,
            dtype=semantic_hidden.dtype,
        )
        return semantic_hidden + gate * context

    def _stop_logits(
        self,
        hidden: torch.Tensor,
        *,
        generated_steps: Optional[torch.Tensor | int] = None,
        speech_units: Optional[torch.Tensor | int] = None,
        progress_target_steps: Optional[torch.Tensor | float] = None,
    ) -> torch.Tensor:
        """Predict stop logits with an optional monotonic text-duration prior."""

        logits = self.stop_head(self.stop_actn(self.stop_proj(hidden)))
        if generated_steps is None or (speech_units is None and progress_target_steps is None):
            return logits

        target_shape = logits.shape[:-1]
        steps = torch.as_tensor(generated_steps, device=logits.device, dtype=torch.float32)
        denominator = torch.as_tensor(
            progress_target_steps if progress_target_steps is not None else speech_units,
            device=logits.device,
            dtype=torch.float32,
        )
        if len(target_shape) == 2:
            if steps.ndim == 1 and steps.shape[0] == target_shape[0]:
                steps = steps.unsqueeze(1)
            if denominator.ndim == 1 and denominator.shape[0] == target_shape[0]:
                denominator = denominator.unsqueeze(1)
        steps, denominator = torch.broadcast_tensors(steps, denominator)
        progress = torch.log(
            (steps + 1.0).clamp_min(1.0) / (denominator + 1.0).clamp_min(1.0)
        )
        progress = torch.broadcast_to(progress, target_shape)
        adjustment = (
            self.stop_progress_scale.float() * progress + self.stop_progress_bias.float()
        ).to(dtype=logits.dtype)
        return logits + torch.stack((-0.5 * adjustment, 0.5 * adjustment), dim=-1)

    def _audio_start_hidden(self, hidden: torch.Tensor, text_tokens: torch.Tensor) -> torch.Tensor:
        """Gather one adapted hidden vector at audio_start for each row."""

        rows = []
        for row_hidden, row_tokens in zip(hidden, text_tokens):
            positions = (row_tokens == self.audio_start_token).nonzero(as_tuple=True)[0]
            idx = int(positions[-1].item()) if positions.numel() else max(row_hidden.size(0) - 1, 0)
            rows.append(row_hidden[idx])
        return torch.stack(rows, dim=0)

    def _duration_prediction(
        self,
        hidden: torch.Tensor,
        text_tokens: torch.Tensor,
        speech_units: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict target latent steps from the causal audio-start state."""

        duration_hidden = self._audio_start_hidden(hidden, text_tokens)
        log_ratio = self.duration_head(duration_hidden).squeeze(-1).float()
        units = torch.as_tensor(speech_units, device=log_ratio.device, dtype=log_ratio.dtype)
        if units.ndim == 0:
            units = units.expand_as(log_ratio)
        predicted_steps = torch.clamp(
            torch.exp(log_ratio) * (units + 1.0) - 1.0,
            min=0.0,
        )
        return log_ratio, predicted_steps

    def _remaining_log_prediction(
        self,
        hidden: torch.Tensor,
        *,
        emitted_steps: Optional[torch.Tensor] = None,
        total_steps_prior: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict log1p remaining steps as a residual over a duration prior.

        The frozen AR state alone does not expose an unambiguous absolute
        generation position. When progress inputs are supplied, the controller
        starts from ``total_steps_prior - emitted_steps`` and only learns the
        correction. Omitting both inputs preserves the legacy absolute-head
        behavior used by older checkpoints and callers.
        """

        residual = self.remaining_head(hidden).squeeze(-1).float()
        if emitted_steps is None and total_steps_prior is None:
            return residual
        if emitted_steps is None or total_steps_prior is None:
            raise ValueError("emitted_steps and total_steps_prior must be provided together")

        emitted = torch.as_tensor(emitted_steps, device=residual.device, dtype=torch.float32)
        total = torch.as_tensor(total_steps_prior, device=residual.device, dtype=torch.float32)
        prior_steps = torch.clamp(total - emitted, min=0.0)
        prior_steps = torch.broadcast_to(prior_steps, residual.shape)
        return torch.log1p(prior_steps) + residual

    @staticmethod
    def _remaining_targets(loss_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return remaining-step targets and the supervised target mask."""

        target_mask = loss_mask > 0
        target_steps = target_mask.sum(dim=1, keepdim=True).to(torch.float32)
        emitted_steps = torch.cumsum(target_mask.to(torch.float32), dim=1)
        remaining_steps = torch.clamp(target_steps - emitted_steps, min=0.0)
        return remaining_steps, target_mask

    @staticmethod
    def _expected_stop_lengths(stop_logits: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
        """Expected target length from stop probabilities and survival mass."""

        stop_probs = torch.softmax(stop_logits.float(), dim=-1)[..., 1]
        values = []
        for probs, mask in zip(stop_probs, loss_mask):
            target_probs = probs[mask > 0]
            if target_probs.numel() == 0:
                values.append(probs.new_zeros(()))
                continue
            survival = torch.cat(
                [
                    target_probs.new_ones(1),
                    torch.cumprod((1.0 - target_probs[:-1]).clamp_min(1.0e-6), dim=0),
                ]
            )
            values.append(survival.sum())
        return torch.stack(values)

    @staticmethod
    def _boundary_weights(
        loss_mask: torch.Tensor,
        *,
        start_patches: int,
        end_patches: int,
        start_weight: float,
        end_weight: float,
    ) -> torch.Tensor:
        weights = loss_mask.clone()
        for row in range(loss_mask.size(0)):
            target = (loss_mask[row] > 0).nonzero(as_tuple=True)[0]
            if target.numel() == 0:
                continue
            if start_patches > 0 and start_weight != 1.0:
                weights[row, target[: int(start_patches)]] *= float(start_weight)
            if end_patches > 0 and end_weight != 1.0:
                weights[row, target[-int(end_patches) :]] *= float(end_weight)
        return weights

    def _sample_decoder_with_grad(
        self,
        *,
        mu: torch.Tensor,
        patch_size: int,
        cond: torch.Tensor,
        n_timesteps: int,
        cfg_value: float = 1.0,
    ) -> torch.Tensor:
        """Run the decoder sampler without its inference-mode wrapper.

        ``UnifiedCFM.forward`` is intentionally decorated with
        ``torch.inference_mode``. Training-only latent speaker and context
        losses need the same Euler path while retaining gradients to ``mu``;
        calling ``solve_euler`` directly preserves that graph and leaves the
        normal inference API unchanged.
        """

        steps = max(1, int(n_timesteps))
        batch = int(mu.size(0))
        noise = torch.randn(
            (batch, self.feat_dim, int(patch_size)),
            device=mu.device,
            dtype=mu.dtype,
        )
        t_span = torch.linspace(1, 0, steps + 1, device=mu.device, dtype=mu.dtype)
        t_span = t_span + (torch.cos(torch.pi / 2 * t_span) - 1 + t_span)
        return self.feat_decoder.solve_euler(
            x=noise,
            t_span=t_span,
            mu=mu,
            cond=cond,
            cfg_value=float(cfg_value),
            use_cfg_zero_star=True,
        )

    def _apply_ref_audio_bottleneck(
        self,
        text_tokens: torch.Tensor,
        audio_mask: torch.Tensor,
        feat_embed_tslm: torch.Tensor,
        feat_embed_lm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optionally collapse isolated reference-audio spans to a speaker/style summary.

        The raw ref-audio prefix is useful for voice cloning but can leak the
        reference clip's linguistic content into the target.  A mean bottleneck
        keeps the no-transcript pathway available while making the conditioning
        much closer to a speaker representation than to audio continuation.
        """

        mode = getattr(self.config, "ref_audio_bottleneck", "none") or "none"
        if mode in {"none", "fixed_k_latent"}:
            # fixed_k_latent changes sequence layout in _make_ref_prefix and
            # BlueMagpiePacker before embeddings reach this function.
            return feat_embed_tslm, feat_embed_lm
        if mode != "mean":
            raise ValueError(
                f"Unsupported ref_audio_bottleneck={mode!r}; "
                "expected 'none', 'mean', or 'fixed_k_latent'"
            )

        out_tslm = feat_embed_tslm.clone()
        out_lm = feat_embed_lm.clone()
        ref_start = self.ref_audio_start_token
        ref_end = self.ref_audio_end_token

        for b in range(text_tokens.shape[0]):
            starts = (text_tokens[b] == ref_start).nonzero(as_tuple=True)[0]
            ends = (text_tokens[b] == ref_end).nonzero(as_tuple=True)[0]
            if starts.numel() == 0 or ends.numel() == 0:
                continue
            start = int(starts[0].item())
            end_candidates = ends[ends > start]
            if end_candidates.numel() == 0:
                continue
            end = int(end_candidates[0].item())
            if end <= start + 1:
                continue
            ref_mask = audio_mask[b, start + 1 : end] > 0
            if not bool(ref_mask.any()):
                continue
            span = slice(start + 1, end)
            pooled_tslm = feat_embed_tslm[b, span, :][ref_mask].mean(dim=0)
            pooled_lm = feat_embed_lm[b, span, :][ref_mask].mean(dim=0)
            out_tslm[b, span, :] = torch.where(
                ref_mask.unsqueeze(-1),
                pooled_tslm.to(out_tslm.dtype).unsqueeze(0),
                out_tslm[b, span, :],
            )
            out_lm[b, span, :] = torch.where(
                ref_mask.unsqueeze(-1),
                pooled_lm.to(out_lm.dtype).unsqueeze(0),
                out_lm[b, span, :],
            )
        return out_tslm, out_lm

    @staticmethod
    def _pool_fixed_k_latents(ref_feat: torch.Tensor, summary_tokens: int) -> torch.Tensor:
        """Pool [T, P, D] reference features into exactly K time positions."""

        k = max(1, int(summary_tokens))
        if ref_feat.size(0) == 0:
            return ref_feat.new_zeros((k,) + tuple(ref_feat.shape[1:]))
        boundaries = torch.linspace(0, ref_feat.size(0), steps=k + 1, device=ref_feat.device)
        pooled = []
        for idx in range(k):
            start = min(int(math.floor(float(boundaries[idx].item()))), ref_feat.size(0) - 1)
            end = max(start + 1, int(math.ceil(float(boundaries[idx + 1].item()))))
            end = min(end, ref_feat.size(0))
            pooled.append(ref_feat[start:end].mean(dim=0))
        return torch.stack(pooled, dim=0)

    def _tokenize(self, text: str) -> List[int]:
        if self.text_tokenizer is None:
            raise ValueError("No tokenizer attached to BlueMagpieModel")
        if hasattr(self.text_tokenizer, "encode"):
            return self.text_tokenizer.encode(text, add_special_tokens=False)
        return self.text_tokenizer(text)

    # ------------------------------------------------------------------ #
    # Training forward
    # ------------------------------------------------------------------ #
    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor,
        labels: torch.Tensor,
        *,
        speaker_centroids: Optional[torch.Tensor] = None,
        spk_mask: Optional[torch.Tensor] = None,
        speech_units: Optional[torch.Tensor] = None,
        continuation_present: Optional[torch.Tensor] = None,
        duration_loss_kind: str = "huber",
        boundary_diff_weight: float = 1.0,
        boundary_start_weight: Optional[float] = None,
        boundary_end_weight: Optional[float] = None,
        boundary_start_patches: int = 0,
        boundary_end_patches: int = 0,
        progress: float = 0.0,
        sample_generate: bool = False,
        sample_generate_timesteps: int = 10,
        sample_stop_generate: bool = False,
        sample_stop_n_timesteps: int = 10,
        sample_stop_cfg_value: float = 1.6,
        sample_stop_max_target_len: int = 128,
        sample_stop_detach_acoustic: bool = True,
        sample_stop_detach_backbone: bool = False,
        overrun_stop_generate: bool = False,
        overrun_stop_steps: int = 8,
        overrun_stop_max_target_len: int = 64,
        overrun_stop_n_timesteps: int = 1,
        overrun_stop_cfg_value: float = 2.0,
        overrun_stop_pre_weight: float = 0.25,
        overrun_stop_endpoint_weight: float = 2.0,
        overrun_stop_post_weight: float = 4.0,
        overrun_stop_min_len: int = 2,
        overrun_stop_detach_backbone: bool = False,
        overrun_stop_checkpoint_backbone: bool = False,
    ):
        del position_ids  # not used (parity with VoxCPM2)

        device = self._runtime_device()
        text_tokens = text_tokens.to(device, dtype=torch.long)
        text_mask = text_mask.to(device, dtype=self._dtype())
        audio_feats = audio_feats.to(device, dtype=self._dtype())
        audio_mask = audio_mask.to(device, dtype=self._dtype())
        loss_mask = loss_mask.to(device, dtype=self._dtype())
        labels = labels.to(device, dtype=torch.long)
        if speech_units is not None:
            speech_units = speech_units.to(device, dtype=torch.float32).reshape(-1)
        if continuation_present is not None:
            continuation_present = continuation_present.to(device, dtype=torch.bool).reshape(-1)

        B, T, P, D = audio_feats.shape
        feat_locenc = self.feat_encoder(audio_feats)
        feat_embed_tslm = self.enc_to_tslm_proj(feat_locenc)  # Barbet input space
        feat_embed_lm = self.enc_to_lm_proj(feat_locenc)  # VoxCPM2 semantic space (RALM fusion)
        feat_embed_tslm, feat_embed_lm = self._apply_ref_audio_bottleneck(
            text_tokens,
            audio_mask,
            feat_embed_tslm,
            feat_embed_lm,
        )

        text_embed = self.base_lm.embed_tokens(text_tokens)
        combined_embed = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed_tslm
        combined_embed = self._inject_speaker(combined_embed, speaker_centroids, spk_mask)

        barbet_hidden = self.base_lm(inputs_embeds=combined_embed)
        tslm_hidden = self.tslm_adapter(barbet_hidden).to(self._dtype())

        enc_outputs = self.fsq_layer(tslm_hidden) * audio_mask.unsqueeze(-1) + tslm_hidden * text_mask.unsqueeze(-1)
        enc_outputs = self._apply_continuation_adapter(
            enc_outputs,
            continuation_present,
            audio_mask > 0,
        )
        lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)
        speaker_vox_bias, speaker_dit_bias = self._speaker_step_biases(
            speaker_centroids,
            spk_mask,
            dtype=lm_hidden.dtype,
        )
        speaker_residual_bias = self._speaker_residual_bias(
            speaker_centroids,
            spk_mask,
            dtype=lm_hidden.dtype,
        )
        lm_hidden = self._add_step_bias(lm_hidden, speaker_vox_bias, loss_mask > 0)

        residual_semantic = self._add_step_bias(enc_outputs, speaker_vox_bias, loss_mask > 0)
        residual_inputs = self.fusion_concat_proj(
            torch.cat((residual_semantic, audio_mask.unsqueeze(-1) * feat_embed_lm), dim=-1)
        )
        residual_outputs, _ = self.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
        residual_outputs = residual_outputs.to(self._dtype())
        residual_hidden = torch.cat(
            (torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]),
            dim=1,
        )

        residual_hidden_for_dit = self._add_step_bias(
            residual_hidden,
            speaker_residual_bias,
            loss_mask > 0,
        )
        dit_hidden = torch.cat(
            (self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(residual_hidden_for_dit)),
            dim=-1,
        )
        dit_hidden = self._add_step_bias(dit_hidden, speaker_dit_bias, loss_mask > 0)
        dit_position_scale = (loss_mask > 0).to(dtype=dit_hidden.dtype)
        continuation_dit_ramp_steps = max(0, int(self.config.continuation_dit_ramp_steps))
        if continuation_dit_ramp_steps > 0:
            target_indices = torch.cumsum(dit_position_scale, dim=1) - 1.0
            dit_position_scale = dit_position_scale * torch.clamp(
                target_indices / float(continuation_dit_ramp_steps),
                min=0.0,
                max=1.0,
            )
        dit_hidden = self._apply_continuation_dit_adapter(
            dit_hidden,
            continuation_present,
            dit_position_scale,
        )
        dit_hidden = rearrange(dit_hidden, "b t c -> (b t) c")

        target_dtype = self._dtype()
        feat_gt = rearrange(audio_feats.to(target_dtype), "b t p d -> (b t) p d")
        feat_cond = torch.cat(
            (torch.zeros_like(audio_feats[:, 0:1, ...]), audio_feats[:, :-1, ...]),
            dim=1,
        )
        feat_cond = rearrange(feat_cond.to(target_dtype), "b t p d -> (b t) p d")

        start_weight = float(boundary_diff_weight if boundary_start_weight is None else boundary_start_weight)
        end_weight = float(boundary_diff_weight if boundary_end_weight is None else boundary_end_weight)
        weighted_loss_mask = self._boundary_weights(
            loss_mask,
            start_patches=max(0, int(boundary_start_patches)),
            end_patches=max(0, int(boundary_end_patches)),
            start_weight=start_weight,
            end_weight=end_weight,
        )
        loss_seq_mask = weighted_loss_mask.unsqueeze(-1).repeat(1, 1, self.patch_size)
        loss_seq_mask = rearrange(loss_seq_mask, "b t p -> (b t) p 1").to(target_dtype)

        diff_loss = self.feat_decoder.compute_loss(
            feat_gt.transpose(1, 2).contiguous(),
            dit_hidden,
            cond=feat_cond.transpose(1, 2).contiguous(),
            tgt_mask=loss_seq_mask.transpose(1, 2).contiguous(),
            progress=progress,
        )

        stop_hidden = self._stop_context_hidden(lm_hidden, residual_hidden)
        stop_progress_steps = torch.cumsum((loss_mask > 0).to(torch.float32), dim=1)
        stop_logits = self._stop_logits(
            stop_hidden,
            generated_steps=stop_progress_steps,
            speech_units=speech_units,
        )
        stop_losses = self.stop_loss(stop_logits.transpose(1, 2), labels)
        denom = torch.clamp(loss_mask.sum(), min=1.0)
        stop_loss = (stop_losses * loss_mask).sum() / denom

        audio_start_hidden = self._audio_start_hidden(tslm_hidden, text_tokens)
        duration_log_ratio = self.duration_head(audio_start_hidden).squeeze(-1).float()
        target_steps = loss_mask.sum(dim=1).float()
        duration_pred_steps = None
        duration_loss = duration_log_ratio.new_zeros(())
        if speech_units is not None:
            duration_pred_steps = torch.clamp(
                torch.exp(duration_log_ratio) * (speech_units + 1.0) - 1.0,
                min=0.0,
            )
            valid_duration = (speech_units > 0) & (target_steps > 0)
            target_log_ratio = torch.log((target_steps + 1.0) / (speech_units + 1.0))
            if bool(valid_duration.any()):
                if duration_loss_kind != "huber":
                    raise ValueError(f"Unsupported duration_loss_kind={duration_loss_kind!r}; expected 'huber'")
                duration_loss = torch.nn.functional.huber_loss(
                    duration_log_ratio[valid_duration],
                    target_log_ratio[valid_duration],
                    reduction="mean",
                )

        remaining_target_steps, remaining_mask = self._remaining_targets(loss_mask)
        remaining_prior_steps = None
        if duration_pred_steps is None:
            remaining_log_pred = self._remaining_log_prediction(stop_hidden)
        else:
            remaining_prior_steps = torch.clamp(
                duration_pred_steps.detach().unsqueeze(1) - stop_progress_steps,
                min=0.0,
            )
            remaining_log_pred = self._remaining_log_prediction(
                stop_hidden,
                emitted_steps=stop_progress_steps,
                total_steps_prior=duration_pred_steps.detach().unsqueeze(1),
            )
        remaining_log_target = torch.log1p(remaining_target_steps)
        remaining_elem = torch.nn.functional.huber_loss(
            remaining_log_pred,
            remaining_log_target,
            reduction="none",
        )
        remaining_loss = (
            remaining_elem * remaining_mask.to(remaining_elem.dtype)
        ).sum() / remaining_mask.sum().clamp_min(1)
        remaining_pred_steps = torch.expm1(
            remaining_log_pred.clamp(min=0.0, max=math.log1p(10000.0))
        )

        expected_stop_steps = self._expected_stop_lengths(stop_logits, loss_mask)
        valid_stop_duration = target_steps > 0
        stop_duration_loss = stop_loss.new_zeros(())
        if bool(valid_stop_duration.any()):
            stop_duration_loss = torch.abs(
                torch.log(expected_stop_steps[valid_stop_duration] + 1.0)
                - torch.log(target_steps[valid_stop_duration] + 1.0)
            ).mean()

        feat_pred = None
        if sample_generate:
            feat_cond_for_sample = feat_cond.transpose(1, 2).contiguous()
            target_positions = loss_mask.reshape(-1) > 0
            feat_pred_flat = torch.zeros_like(feat_gt)
            if bool(target_positions.any()):
                feat_pred_target = self._sample_decoder_with_grad(
                    mu=dit_hidden[target_positions],
                    patch_size=self.patch_size,
                    cond=feat_cond_for_sample[target_positions],
                    n_timesteps=max(int(sample_generate_timesteps), 1),
                ).transpose(1, 2)
                feat_pred_flat[target_positions] = feat_pred_target.to(feat_pred_flat.dtype)
            feat_pred = rearrange(
                feat_pred_flat,
                "(b t) p d -> b d (t p)",
                b=B,
                p=self.patch_size,
            )

        feat_gt_tensor = rearrange(feat_gt, "(b t) p d -> b d (t p)", b=B, p=self.patch_size)

        sample_stop_logits = None
        sample_stop_mask = None
        if sample_stop_generate:
            sample_stop_logits, sample_stop_mask = self._generated_context_stop_training(
                text_tokens=text_tokens,
                text_mask=text_mask,
                audio_feats=audio_feats,
                audio_mask=audio_mask,
                loss_mask=loss_mask,
                text_embed=text_embed,
                dit_hidden=dit_hidden,
                feat_cond=feat_cond,
                sample_n_timesteps=sample_stop_n_timesteps,
                sample_cfg_value=sample_stop_cfg_value,
                max_target_len=sample_stop_max_target_len,
                detach_acoustic=sample_stop_detach_acoustic,
                detach_backbone=sample_stop_detach_backbone,
                speaker_centroids=speaker_centroids,
                spk_mask=spk_mask,
                speaker_vox_bias=speaker_vox_bias,
                continuation_present=continuation_present,
                speech_units=speech_units,
            )

        overrun_stop_logits = None
        overrun_stop_labels = None
        overrun_stop_weights = None
        overrun_remaining_log_pred = None
        overrun_remaining_target_steps = None
        if overrun_stop_generate:
            (
                overrun_stop_logits,
                overrun_stop_labels,
                overrun_stop_weights,
                overrun_remaining_log_pred,
                overrun_remaining_target_steps,
            ) = self._free_running_overrun_stop_training(
                text_mask=text_mask,
                audio_feats=audio_feats,
                audio_mask=audio_mask,
                loss_mask=loss_mask,
                feat_embed_tslm=feat_embed_tslm,
                feat_embed_lm=feat_embed_lm,
                combined_embed=combined_embed,
                overrun_steps=overrun_stop_steps,
                max_target_len=overrun_stop_max_target_len,
                sample_n_timesteps=overrun_stop_n_timesteps,
                sample_cfg_value=overrun_stop_cfg_value,
                pre_stop_weight=overrun_stop_pre_weight,
                endpoint_weight=overrun_stop_endpoint_weight,
                post_stop_weight=overrun_stop_post_weight,
                min_len=overrun_stop_min_len,
                detach_backbone=overrun_stop_detach_backbone,
                checkpoint_backbone=overrun_stop_checkpoint_backbone,
                speaker_vox_bias=speaker_vox_bias,
                speaker_residual_bias=speaker_residual_bias,
                speaker_dit_bias=speaker_dit_bias,
                continuation_present=continuation_present,
                speech_units=speech_units,
            )

        return {
            "loss/diff": diff_loss,
            "loss/stop": stop_loss,
            "loss/duration": duration_loss,
            "loss/stop_duration": stop_duration_loss,
            "loss/remaining_duration": remaining_loss,
            "feat_gt": feat_gt_tensor,
            "feat_pred": feat_pred,
            "stop_logits": stop_logits,
            "sample_stop_logits": sample_stop_logits,
            "sample_stop_mask": sample_stop_mask,
            "overrun_stop_logits": overrun_stop_logits,
            "overrun_stop_labels": overrun_stop_labels,
            "overrun_stop_weights": overrun_stop_weights,
            "overrun_remaining_log_pred": overrun_remaining_log_pred,
            "overrun_remaining_target_steps": overrun_remaining_target_steps,
            "audio_start_hidden": audio_start_hidden,
            "duration/log_ratio": duration_log_ratio,
            "duration/pred_steps": duration_pred_steps,
            "duration/target_steps": target_steps,
            "duration/expected_stop_steps": expected_stop_steps,
            "remaining/log_pred": remaining_log_pred,
            "remaining/pred_steps": remaining_pred_steps,
            "remaining/target_steps": remaining_target_steps,
            "remaining/mask": remaining_mask,
            "remaining/prior_steps": remaining_prior_steps,
            "stop_progress/scale": self.stop_progress_scale.float(),
            "stop_progress/bias": self.stop_progress_bias.float(),
            # Pre-FSQ adapted hidden states, for hidden-space distillation
            # against the original VoxCPM2 TSLM (see README, stage 0).
            "tslm_hidden": tslm_hidden,
        }

    def _generated_context_stop_training(
        self,
        *,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        text_embed: torch.Tensor,
        dit_hidden: torch.Tensor,
        feat_cond: torch.Tensor,
        sample_n_timesteps: int,
        sample_cfg_value: float,
        max_target_len: int,
        detach_acoustic: bool,
        detach_backbone: bool,
        speaker_centroids: Optional[torch.Tensor],
        spk_mask: Optional[torch.Tensor],
        speaker_vox_bias: Optional[torch.Tensor],
        continuation_present: Optional[torch.Tensor] = None,
        speech_units: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Recompute stop logits after replacing targets with sampled latents.

        The regular stop loss sees gold acoustic context. Inference sees the
        model's own latents. This path samples only the supervised target span,
        preserves any real prefix/reference audio, then reruns the semantic LM
        so every target stop label is evaluated under generated context.
        """

        target_counts = loss_mask.sum(dim=1)
        valid_rows = target_counts > 0
        if int(max_target_len) > 0:
            valid_rows &= target_counts <= int(max_target_len)
        sample_mask = loss_mask * valid_rows.to(loss_mask.dtype).unsqueeze(1)
        selected = sample_mask.reshape(-1) > 0
        if not bool(selected.any()):
            return None, None

        feat_cond_for_sample = feat_cond.transpose(1, 2).contiguous()
        sample_kwargs = {
            "mu": dit_hidden[selected],
            "patch_size": self.patch_size,
            "cond": feat_cond_for_sample[selected],
            "n_timesteps": max(int(sample_n_timesteps), 1),
            "cfg_value": float(sample_cfg_value),
        }
        if detach_acoustic:
            detached_sample_kwargs = {
                key: value.detach() if isinstance(value, torch.Tensor) else value
                for key, value in sample_kwargs.items()
            }
            with torch.no_grad():
                pred_target = self._sample_decoder_with_grad(**detached_sample_kwargs)
            pred_target = pred_target.detach()
        else:
            pred_target = self._sample_decoder_with_grad(**sample_kwargs)
        pred_target = pred_target.transpose(1, 2).contiguous()

        batch_size, seq_len, patch_size, feat_dim = audio_feats.shape
        flat_audio = audio_feats.reshape(batch_size * seq_len, patch_size, feat_dim)
        pred_target = pred_target.to(device=flat_audio.device, dtype=flat_audio.dtype)
        selected_indices = torch.nonzero(selected, as_tuple=False).flatten()
        mixed_audio = flat_audio.index_copy(0, selected_indices, pred_target)
        mixed_audio = mixed_audio.reshape(batch_size, seq_len, patch_size, feat_dim)

        generated_locenc = self.feat_encoder(mixed_audio.to(self._dtype()))
        generated_tslm_embed = self.enc_to_tslm_proj(generated_locenc)
        generated_lm_embed = self.enc_to_lm_proj(generated_locenc)
        generated_tslm_embed, generated_lm_embed = self._apply_ref_audio_bottleneck(
            text_tokens,
            audio_mask,
            generated_tslm_embed,
            generated_lm_embed,
        )
        generated_combined = (
            text_mask.unsqueeze(-1) * text_embed
            + audio_mask.unsqueeze(-1) * generated_tslm_embed
        )
        generated_combined = self._inject_speaker(generated_combined, speaker_centroids, spk_mask)
        generated_barbet = self.base_lm(inputs_embeds=generated_combined)
        generated_hidden = self.tslm_adapter(generated_barbet).to(self._dtype())
        generated_hidden = (
            self.fsq_layer(generated_hidden) * audio_mask.unsqueeze(-1)
            + generated_hidden * text_mask.unsqueeze(-1)
        )
        generated_hidden = self._apply_continuation_adapter(
            generated_hidden,
            continuation_present,
            audio_mask > 0,
        )
        generated_lm_hidden = torch.cat(
            (torch.zeros_like(generated_hidden[:, 0:1, :]), generated_hidden[:, :-1, :]),
            dim=1,
        )
        generated_lm_hidden = self._add_step_bias(
            generated_lm_hidden,
            speaker_vox_bias,
            sample_mask > 0,
        )
        generated_residual_hidden = None
        if self._stop_context_enabled():
            generated_residual_semantic = self._add_step_bias(
                generated_hidden,
                speaker_vox_bias,
                sample_mask > 0,
            )
            generated_residual_inputs = self.fusion_concat_proj(
                torch.cat(
                    (
                        generated_residual_semantic,
                        audio_mask.unsqueeze(-1) * generated_lm_embed,
                    ),
                    dim=-1,
                )
            )
            generated_residual_outputs, _ = self.residual_lm(
                inputs_embeds=generated_residual_inputs,
                is_causal=True,
            )
            generated_residual_outputs = generated_residual_outputs.to(self._dtype())
            generated_residual_hidden = torch.cat(
                (
                    torch.zeros_like(generated_residual_outputs[:, 0:1, :]),
                    generated_residual_outputs[:, :-1, :],
                ),
                dim=1,
            )
        stop_semantic = generated_lm_hidden.detach() if detach_backbone else generated_lm_hidden
        stop_residual = (
            generated_residual_hidden.detach()
            if detach_backbone and generated_residual_hidden is not None
            else generated_residual_hidden
        )
        stop_input = self._stop_context_hidden(stop_semantic, stop_residual)
        stop_progress_steps = torch.cumsum((sample_mask > 0).to(torch.float32), dim=1)
        logits = self._stop_logits(
            stop_input,
            generated_steps=stop_progress_steps,
            speech_units=speech_units,
        )
        return logits, sample_mask

    def _free_running_overrun_stop_training(
        self,
        *,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        feat_embed_tslm: torch.Tensor,
        feat_embed_lm: torch.Tensor,
        combined_embed: torch.Tensor,
        overrun_steps: int,
        max_target_len: int,
        sample_n_timesteps: int,
        sample_cfg_value: float,
        pre_stop_weight: float,
        endpoint_weight: float,
        post_stop_weight: float,
        min_len: int,
        detach_backbone: bool = False,
        checkpoint_backbone: bool = False,
        speaker_vox_bias: Optional[torch.Tensor] = None,
        speaker_residual_bias: Optional[torch.Tensor] = None,
        speaker_dit_bias: Optional[torch.Tensor] = None,
        continuation_present: Optional[torch.Tensor] = None,
        speech_units: Optional[torch.Tensor] = None,
    ) -> tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """Free-run past the target endpoint and supervise stop logits.

        Teacher-forced stop labels only expose the endpoint under gold acoustic
        context.  Inference sees generated acoustic context, so a weak stop head
        tends to overrun. This mirrors VoxCPM2's rescue path for that mismatch.
        """

        if audio_feats.size(0) > 1:
            outputs = []
            for idx in range(audio_feats.size(0)):
                sample = self._free_running_overrun_stop_training(
                    text_mask=text_mask[idx : idx + 1],
                    audio_feats=audio_feats[idx : idx + 1],
                    audio_mask=audio_mask[idx : idx + 1],
                    loss_mask=loss_mask[idx : idx + 1],
                    feat_embed_tslm=feat_embed_tslm[idx : idx + 1],
                    feat_embed_lm=feat_embed_lm[idx : idx + 1],
                    combined_embed=combined_embed[idx : idx + 1],
                    overrun_steps=overrun_steps,
                    max_target_len=max_target_len,
                    sample_n_timesteps=sample_n_timesteps,
                    sample_cfg_value=sample_cfg_value,
                    pre_stop_weight=pre_stop_weight,
                    endpoint_weight=endpoint_weight,
                    post_stop_weight=post_stop_weight,
                    min_len=min_len,
                    detach_backbone=detach_backbone,
                    checkpoint_backbone=checkpoint_backbone,
                    speaker_vox_bias=(speaker_vox_bias[idx : idx + 1] if speaker_vox_bias is not None else None),
                    speaker_residual_bias=(
                        speaker_residual_bias[idx : idx + 1]
                        if speaker_residual_bias is not None
                        else None
                    ),
                    speaker_dit_bias=(speaker_dit_bias[idx : idx + 1] if speaker_dit_bias is not None else None),
                    continuation_present=(
                        continuation_present[idx : idx + 1]
                        if continuation_present is not None
                        else None
                    ),
                    speech_units=(speech_units[idx : idx + 1] if speech_units is not None else None),
                )
                if sample[0] is not None:
                    outputs.append(sample)
            if not outputs:
                return None, None, None, None, None

            max_steps = max(item[0].size(1) for item in outputs)
            padded_logits = []
            padded_labels = []
            padded_weights = []
            padded_remaining_pred = []
            padded_remaining_targets = []
            for logits, labels, weights, remaining_pred, remaining_targets in outputs:
                pad_steps = max_steps - logits.size(1)
                if pad_steps > 0:
                    padded_logits.append(
                        torch.cat(
                            (
                                logits,
                                torch.zeros(
                                    (1, pad_steps, logits.size(-1)),
                                    device=logits.device,
                                    dtype=logits.dtype,
                                ),
                            ),
                            dim=1,
                        )
                    )
                    padded_labels.append(
                        torch.cat(
                            (
                                labels,
                                torch.zeros((1, pad_steps), device=labels.device, dtype=labels.dtype),
                            ),
                            dim=1,
                        )
                    )
                    padded_weights.append(
                        torch.cat(
                            (
                                weights,
                                torch.zeros((1, pad_steps), device=weights.device, dtype=weights.dtype),
                            ),
                            dim=1,
                        )
                    )
                    padded_remaining_pred.append(
                        torch.cat(
                            (
                                remaining_pred,
                                torch.zeros(
                                    (1, pad_steps),
                                    device=remaining_pred.device,
                                    dtype=remaining_pred.dtype,
                                ),
                            ),
                            dim=1,
                        )
                    )
                    padded_remaining_targets.append(
                        torch.cat(
                            (
                                remaining_targets,
                                torch.zeros(
                                    (1, pad_steps),
                                    device=remaining_targets.device,
                                    dtype=remaining_targets.dtype,
                                ),
                            ),
                            dim=1,
                        )
                    )
                else:
                    padded_logits.append(logits)
                    padded_labels.append(labels)
                    padded_weights.append(weights)
                    padded_remaining_pred.append(remaining_pred)
                    padded_remaining_targets.append(remaining_targets)
            return (
                torch.cat(padded_logits, dim=0),
                torch.cat(padded_labels, dim=0),
                torch.cat(padded_weights, dim=0),
                torch.cat(padded_remaining_pred, dim=0),
                torch.cat(padded_remaining_targets, dim=0),
            )

        target_positions = torch.nonzero(loss_mask[0] > 0, as_tuple=False).flatten()
        if target_positions.numel() == 0:
            return None, None, None, None, None

        target_len = int(target_positions.numel())
        max_target_len = int(max_target_len)
        if max_target_len > 0 and target_len > max_target_len:
            return None, None, None, None, None

        first_target = int(target_positions[0].item())
        if first_target <= 0:
            raise ValueError("overrun_stop_loss needs a non-empty prefix before target audio")

        target_dtype = self._dtype()
        total_steps = max(target_len + max(int(overrun_steps), 0), 1)
        ar_inputs = combined_embed[:, :first_target, :]
        ar_feat_embed_lm = feat_embed_lm[:, :first_target, :]
        ar_text_mask = text_mask[:, :first_target]
        ar_audio_mask = audio_mask[:, :first_target]
        ar_generated_mask = torch.zeros_like(ar_audio_mask)
        prefix_feat_cond = audio_feats[:, first_target - 1, :, :]

        def run_sequence(
            inputs: torch.Tensor,
            feat_inputs_lm: torch.Tensor,
            text_mask_in: torch.Tensor,
            audio_mask_in: torch.Tensor,
            generated_mask_in: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            barbet_hidden = self.base_lm(inputs_embeds=inputs)
            tslm_hidden = self.tslm_adapter(barbet_hidden).to(target_dtype)
            enc_outputs = (
                self.fsq_layer(tslm_hidden) * audio_mask_in.unsqueeze(-1)
                + tslm_hidden * text_mask_in.unsqueeze(-1)
            )
            enc_outputs = self._apply_continuation_adapter(
                enc_outputs,
                continuation_present,
                audio_mask_in > 0,
            )
            residual_semantic = self._add_step_bias(enc_outputs, speaker_vox_bias, generated_mask_in > 0)
            residual_inputs = self.fusion_concat_proj(
                torch.cat((residual_semantic, audio_mask_in.unsqueeze(-1) * feat_inputs_lm), dim=-1)
            )
            residual_outputs, _ = self.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
            return enc_outputs, residual_outputs.to(target_dtype)

        logits = []
        remaining_log_predictions = []
        remaining_total_prior_steps = None
        zero_text = torch.zeros((1, 1), device=text_mask.device, dtype=text_mask.dtype)
        one_audio = torch.ones((1, 1), device=audio_mask.device, dtype=audio_mask.dtype)

        for generated_index in range(total_steps):
            sequence_args = (
                ar_inputs,
                ar_feat_embed_lm,
                ar_text_mask,
                ar_audio_mask,
                ar_generated_mask,
            )
            if checkpoint_backbone and torch.is_grad_enabled():
                enc_outputs, residual_outputs = activation_checkpoint(
                    run_sequence,
                    *sequence_args,
                    use_reentrant=False,
                )
            else:
                enc_outputs, residual_outputs = run_sequence(*sequence_args)
            lm_hidden_step = self._add_step_bias(enc_outputs[:, -1, :], speaker_vox_bias)
            residual_hidden_step = residual_outputs[:, -1, :]
            stop_semantic = lm_hidden_step.detach() if detach_backbone else lm_hidden_step
            stop_residual = residual_hidden_step.detach() if detach_backbone else residual_hidden_step
            stop_hidden = self._stop_context_hidden(stop_semantic, stop_residual)
            if remaining_total_prior_steps is None and speech_units is not None:
                text_positions = torch.nonzero(ar_text_mask[0] > 0, as_tuple=False).flatten()
                if text_positions.numel() > 0:
                    duration_hidden = enc_outputs[:, int(text_positions[-1].item()), :]
                    duration_log_ratio = self.duration_head(duration_hidden).squeeze(-1).float()
                    remaining_total_prior_steps = torch.clamp(
                        torch.exp(duration_log_ratio) * (speech_units.float() + 1.0) - 1.0,
                        min=0.0,
                    ).detach()
            if remaining_total_prior_steps is None:
                remaining_prediction = self._remaining_log_prediction(stop_hidden)
            else:
                emitted_steps = torch.full_like(
                    remaining_total_prior_steps,
                    float(generated_index + 1),
                )
                remaining_prediction = self._remaining_log_prediction(
                    stop_hidden,
                    emitted_steps=emitted_steps,
                    total_steps_prior=remaining_total_prior_steps,
                )
            remaining_log_predictions.append(remaining_prediction.unsqueeze(1))
            logits.append(
                self._stop_logits(
                    stop_hidden,
                    generated_steps=generated_index + 1,
                    speech_units=speech_units,
                ).unsqueeze(1)
            )

            residual_hidden_for_dit = self._add_step_bias(
                residual_hidden_step,
                speaker_residual_bias,
            )
            dit_hidden = torch.cat(
                (
                    self.lm_to_dit_proj(lm_hidden_step),
                    self.res_to_dit_proj(residual_hidden_for_dit),
                ),
                dim=-1,
            )
            dit_hidden = self._add_step_bias(dit_hidden, speaker_dit_bias)
            continuation_dit_ramp_steps = max(0, int(self.config.continuation_dit_ramp_steps))
            continuation_dit_scale = (
                min(1.0, generated_index / float(continuation_dit_ramp_steps))
                if continuation_dit_ramp_steps > 0
                else 1.0
            )
            dit_hidden = self._apply_continuation_dit_adapter(
                dit_hidden,
                continuation_present,
                torch.full(
                    (dit_hidden.shape[0],),
                    continuation_dit_scale,
                    device=dit_hidden.device,
                    dtype=dit_hidden.dtype,
                ),
            )
            pred_seq = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                n_timesteps=max(int(sample_n_timesteps), 1),
                cfg_value=sample_cfg_value,
            )
            pred_feat = pred_seq.transpose(1, 2).contiguous()
            prefix_feat_cond = pred_feat

            pred_locenc = self.feat_encoder(pred_feat.unsqueeze(1).to(target_dtype))
            pred_embed_tslm = self.enc_to_tslm_proj(pred_locenc)
            pred_embed_lm = self.enc_to_lm_proj(pred_locenc)
            ar_inputs = torch.cat((ar_inputs, pred_embed_tslm), dim=1)
            ar_feat_embed_lm = torch.cat((ar_feat_embed_lm, pred_embed_lm), dim=1)
            ar_text_mask = torch.cat((ar_text_mask, zero_text), dim=1)
            ar_audio_mask = torch.cat((ar_audio_mask, one_audio), dim=1)
            ar_generated_mask = torch.cat((ar_generated_mask, one_audio), dim=1)

        stop_logits = torch.cat(logits, dim=1)
        labels = torch.zeros((1, total_steps), device=stop_logits.device, dtype=torch.long)
        labels[:, target_len - 1 :] = 1

        weights = torch.full((1, total_steps), float(pre_stop_weight), device=stop_logits.device, dtype=torch.float32)
        weights[:, target_len - 1] = float(endpoint_weight)
        if target_len < total_steps:
            weights[:, target_len:] = float(post_stop_weight)
        if min_len >= 0:
            weights[:, : min(int(min_len) + 1, total_steps)] = 0.0
        remaining_log_pred = torch.cat(remaining_log_predictions, dim=1)
        emitted_steps = torch.arange(
            1,
            total_steps + 1,
            device=remaining_log_pred.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        remaining_target_steps = torch.clamp(float(target_len) - emitted_steps, min=0.0)
        return stop_logits, labels, weights, remaining_log_pred, remaining_target_steps

    # ------------------------------------------------------------------ #
    # Input assembly (the four VoxCPM2 prompting modes)
    # ------------------------------------------------------------------ #
    def _encode_wav(
        self,
        wav_path: str,
        padding_mode: str = "right",
    ) -> torch.Tensor:
        audio, _ = librosa.load(wav_path, sr=self._encode_sample_rate, mono=True)
        audio = torch.from_numpy(audio).unsqueeze(0)
        patch_len = self.patch_size * self.chunk_size
        if audio.size(1) % patch_len != 0:
            padding_size = patch_len - audio.size(1) % patch_len
            pad = (padding_size, 0) if padding_mode == "left" else (0, padding_size)
            audio = torch.nn.functional.pad(audio, pad)
        device = self._runtime_device()
        feat = self.audio_vae.encode(audio.to(device), self._encode_sample_rate).cpu()
        return feat.view(self.audio_vae.latent_dim, -1, self.patch_size).permute(1, 2, 0)

    def _make_ref_prefix(self, ref_feat: torch.Tensor, device: torch.device):
        if self.config.ref_audio_bottleneck == "fixed_k_latent":
            ref_feat = self._pool_fixed_k_latents(ref_feat, self.config.ref_audio_summary_tokens)
        ref_len = ref_feat.size(0)
        z1 = torch.zeros((1, self.patch_size, self.audio_vae.latent_dim), dtype=torch.float32, device=device)
        tokens = torch.cat(
            [
                torch.tensor([self.ref_audio_start_token], dtype=torch.int32, device=device),
                torch.zeros(ref_len, dtype=torch.int32, device=device),
                torch.tensor([self.ref_audio_end_token], dtype=torch.int32, device=device),
            ]
        )
        feats = torch.cat([z1, ref_feat, z1], dim=0)
        t_mask = torch.cat(
            [
                torch.tensor([1], dtype=torch.int32),
                torch.zeros(ref_len, dtype=torch.int32),
                torch.tensor([1], dtype=torch.int32),
            ]
        ).to(device)
        a_mask = torch.cat(
            [
                torch.tensor([0], dtype=torch.int32),
                torch.ones(ref_len, dtype=torch.int32),
                torch.tensor([0], dtype=torch.int32),
            ]
        ).to(device)
        return tokens, feats, t_mask, a_mask

    def _build_inputs(
        self,
        text: str,
        ref_feat: Optional[torch.Tensor] = None,
        prompt_feat: Optional[torch.Tensor] = None,
        speaker_slot: str = "none",
    ):
        """Assemble (text_token, audio_feat, text_mask, audio_mask, spk_mask).

        Layout: [spk?] [ref prefix?] [text + audio_start] [prompt audio?]

        ``speaker_slot`` is "none", "null", or "centroid". The null slot keeps
        the learned [spk] token embedding, matching speaker-dropout training.
        The centroid slot is filled by the projected speaker vector.
        """
        if speaker_slot not in {"none", "null", "centroid"}:
            raise ValueError(f"speaker_slot must be one of none/null/centroid, got {speaker_slot!r}")

        text_token = torch.LongTensor(self._tokenize(text))
        text_token = torch.cat(
            [
                text_token,
                torch.tensor([self.audio_start_token], dtype=torch.long, device=text_token.device),
            ],
            dim=-1,
        )
        text_length = text_token.shape[0]
        device = text_token.device

        text_pad_feat = torch.zeros(
            (text_length, self.patch_size, self.audio_vae.latent_dim),
            dtype=torch.float32,
            device=device,
        )

        tokens = [text_token]
        feats = [text_pad_feat]
        t_masks = [torch.ones(text_length, dtype=torch.int32, device=device)]
        a_masks = [torch.zeros(text_length, dtype=torch.int32, device=device)]
        s_masks = [torch.zeros(text_length, dtype=torch.int32, device=device)]

        if ref_feat is not None:
            ref_tokens, ref_feats, ref_t_mask, ref_a_mask = self._make_ref_prefix(ref_feat, device)
            tokens.insert(0, ref_tokens.long())
            feats.insert(0, ref_feats)
            t_masks.insert(0, ref_t_mask)
            a_masks.insert(0, ref_a_mask)
            s_masks.insert(0, torch.zeros(ref_tokens.shape[0], dtype=torch.int32, device=device))

        if speaker_slot != "none":
            one_feat = torch.zeros((1, self.patch_size, self.audio_vae.latent_dim), dtype=torch.float32, device=device)
            tokens.insert(0, torch.tensor([self.spk_token], dtype=torch.long, device=device))
            feats.insert(0, one_feat)
            t_masks.insert(
                0,
                torch.ones(1, dtype=torch.int32, device=device)
                if speaker_slot == "null"
                else torch.zeros(1, dtype=torch.int32, device=device),
            )
            a_masks.insert(0, torch.zeros(1, dtype=torch.int32, device=device))
            s_masks.insert(
                0,
                torch.ones(1, dtype=torch.int32, device=device)
                if speaker_slot == "centroid"
                else torch.zeros(1, dtype=torch.int32, device=device),
            )

        if prompt_feat is not None:
            prompt_len = prompt_feat.size(0)
            tokens.append(torch.zeros(prompt_len, dtype=torch.long, device=device))
            feats.append(prompt_feat)
            t_masks.append(torch.zeros(prompt_len, dtype=torch.int32, device=device))
            a_masks.append(torch.ones(prompt_len, dtype=torch.int32, device=device))
            s_masks.append(torch.zeros(prompt_len, dtype=torch.int32, device=device))

        return (
            torch.cat(tokens),
            torch.cat(feats, dim=0),
            torch.cat(t_masks),
            torch.cat(a_masks),
            torch.cat(s_masks),
        )

    # ------------------------------------------------------------------ #
    # Generation
    # ------------------------------------------------------------------ #
    def generate(
        self,
        *args,
        return_info: bool = False,
        max_chars: Optional[int] = DEFAULT_MAX_CHARS,
        **kwargs,
    ):
        """Generate waveform, optionally returning generation diagnostics.

        The default return type remains a waveform tensor. With
        ``return_info=True`` the result is ``(waveform, info_dict)``.

        Text longer than ``max_chars`` characters (after normalization) is split
        at sentence ends into chunks of at most ``max_chars``. Each chunk is
        synthesized on its own and the pieces are joined with short pauses,
        because one pass over a long paragraph can skip words (issue #10).
        ``max_chars=None`` or ``0`` turns this off.
        """

        target_text, rest, kwargs = _pop_target_text(args, kwargs)
        chunks = self._long_text_chunks(target_text, max_chars, kwargs)
        if chunks is None:
            return next_and_close(
                self._generate(target_text, *rest, streaming=False, return_info=return_info, **kwargs)
            )

        speed = _check_speed(kwargs.pop("speed", 1.0))
        pieces: list[torch.Tensor] = []
        infos: list[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            out = next_and_close(
                self._generate(chunk, *rest, streaming=False, return_info=return_info, speed=1.0, **kwargs)
            )
            audio, info = out if return_info else (out, None)
            pieces.append(audio)
            if info is not None:
                infos.append(info)
            if idx + 1 < len(chunks):
                pieces.append(self._chunk_pause(chunk, audio))
        audio = torch.cat(pieces, dim=-1)
        if speed != 1.0:
            audio = change_speed(audio, speed, self.sample_rate)
        if return_info:
            return audio, {"chunk_texts": list(chunks), "chunks": infos}
        return audio

    def generate_streaming(
        self,
        *args,
        max_chars: Optional[int] = DEFAULT_MAX_CHARS,
        **kwargs,
    ) -> Generator[torch.Tensor, None, None]:
        """Stream waveform pieces. Long text is split as in :meth:`generate`."""

        target_text, rest, kwargs = _pop_target_text(args, kwargs)
        chunks = self._long_text_chunks(target_text, max_chars, kwargs)
        if chunks is None:
            return self._generate(target_text, *rest, streaming=True, **kwargs)
        return self._stream_chunks(chunks, rest, kwargs)

    def _stream_chunks(self, chunks, rest, kwargs) -> Generator[torch.Tensor, None, None]:
        for idx, chunk in enumerate(chunks):
            last = None
            for piece in self._generate(chunk, *rest, streaming=True, **kwargs):
                last = piece
                yield piece
            if idx + 1 < len(chunks):
                yield self._chunk_pause(chunk, last)

    def _long_text_chunks(self, target_text: str, max_chars: Optional[int], kwargs) -> Optional[list[str]]:
        """Return the chunks to synthesize, or ``None`` to synthesize in one pass."""

        if not max_chars or int(max_chars) <= 0 or kwargs.get("force_length_steps") is not None:
            return None
        text = normalize_tts_text(target_text)
        if len(text) <= int(max_chars):
            return None
        chunks = [c for c in split_text_for_tts(text, int(max_chars)) if c.strip()]
        return chunks if len(chunks) > 1 else None

    def _chunk_pause(self, chunk_text: str, like: Optional[torch.Tensor]) -> torch.Tensor:
        samples = int(round(punctuation_pause_seconds(chunk_text, 0.25) * int(self.sample_rate)))
        if like is None:
            return torch.zeros(1, samples, dtype=torch.float32)
        return torch.zeros(*like.shape[:-1], samples, dtype=like.dtype, device=like.device)

    @torch.inference_mode()
    def _generate(
        self,
        target_text: str,
        prompt_text: str = "",
        prompt_wav_path: str = "",
        speaker_prompt: str = "",
        reference_wav_path: str = "",
        speaker_centroid: Optional[torch.Tensor] = None,
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        generation_seed: Optional[int] = None,
        retry_badcase: bool = False,
        retry_badcase_max_times: int = 3,
        retry_badcase_ratio_threshold: float = 6.0,
        use_null_speaker: bool = True,
        stop_threshold: float = 0.5,
        stop_consecutive: int = 1,
        collect_stop_probs: bool = False,
        force_length_steps: Optional[int] = None,
        duration_prior_path: str = "",
        duration_stop_guidance: str = "off",
        duration_lower_quantile: str = "q05",
        duration_upper_quantile: str = "q99",
        duration_hazard_strength: float = 1.0,
        duration_force_upper: bool = True,
        duration_head_lower_ratio: float = 0.9,
        duration_head_upper_ratio: float = 1.4,
        remaining_guidance_strength: float = 0.0,
        remaining_stop_threshold: float = 0.5,
        stop_progress_source: str = "speech_units",
        return_info: bool = False,
        streaming: bool = False,
        streaming_prefix_len: int = 4,
        speed: float = 1.0,
    ) -> Generator[Union[torch.Tensor, tuple[torch.Tensor, Dict[str, Any]]], None, None]:
        """``speed`` changes the speaking rate after synthesis without changing
        pitch (WSOLA time stretch, 0.5 to 2.0; below one is slower). Streaming
        mode only supports ``speed=1.0``."""
        speed = _check_speed(speed)
        if streaming and speed != 1.0:
            raise ValueError("speed is not supported in streaming mode; use generate(..., speed=...) instead.")
        if retry_badcase and streaming:
            warnings.warn("Retry on bad cases is not supported in streaming mode, setting retry_badcase=False.")
            retry_badcase = False
        if return_info and streaming:
            raise ValueError("return_info is supported by non-streaming generate() only")
        if not 0.0 <= float(stop_threshold) <= 1.0:
            raise ValueError("stop_threshold must be between 0 and 1")
        if int(stop_consecutive) < 1:
            raise ValueError("stop_consecutive must be >= 1")
        if force_length_steps is not None and int(force_length_steps) < 1:
            raise ValueError("force_length_steps must be >= 1 when provided")
        if duration_stop_guidance not in {"off", "constant", "quantile", "head"}:
            raise ValueError("duration_stop_guidance must be off, constant, quantile, or head")
        if not 0.0 < float(duration_head_lower_ratio) <= 1.0:
            raise ValueError("duration_head_lower_ratio must be in (0, 1]")
        if float(duration_head_upper_ratio) < 1.0:
            raise ValueError("duration_head_upper_ratio must be >= 1")
        if float(remaining_guidance_strength) < 0.0:
            raise ValueError("remaining_guidance_strength must be non-negative")
        if float(remaining_stop_threshold) < 0.0:
            raise ValueError("remaining_stop_threshold must be non-negative")
        if stop_progress_source not in {"speech_units", "duration_head"}:
            raise ValueError("stop_progress_source must be speech_units or duration_head")

        device = self._runtime_device()
        noise_generator = None
        if generation_seed is not None:
            noise_generator = torch.Generator(device=torch.device(device))
            noise_generator.manual_seed(int(generation_seed))
        ref_feat = self._encode_wav(reference_wav_path, padding_mode="right") if reference_wav_path else None
        prompt_feat = self._encode_wav(prompt_wav_path, padding_mode="left") if prompt_wav_path else None
        target_text = normalize_tts_text(target_text)
        duration_speech_units = count_speech_units(target_text)
        duration_stop_policy = None
        use_duration_head_stop = force_length_steps is None and duration_stop_guidance == "head"
        if force_length_steps is None and duration_stop_guidance not in {"off", "head"}:
            quantile_prior = None
            if duration_stop_guidance == "quantile":
                if not duration_prior_path:
                    raise ValueError("quantile duration guidance requires duration_prior_path")
                quantile_prior = load_duration_prior(duration_prior_path)
            duration_stop_policy = DurationStopPolicy.for_text(
                target_text,
                mode=duration_stop_guidance,
                quantile_prior=quantile_prior,
                lower_quantile=duration_lower_quantile,
                upper_quantile=duration_upper_quantile,
                hazard_strength=duration_hazard_strength,
                force_upper=duration_force_upper,
            )
        prompt_text = normalize_tts_text(prompt_text) if prompt_text else ""
        speaker_prompt = normalize_tts_text(speaker_prompt) if speaker_prompt else ""
        if speaker_prompt and prompt_feat is not None:
            raise ValueError("speaker_prompt cannot be combined with prompt_wav_path/prompt_text continuation")
        if speaker_prompt:
            text = format_speaker_prompt_text(target_text, speaker_prompt)
        else:
            text = (prompt_text + target_text) if prompt_feat is not None else target_text

        speaker_centroids = None
        if speaker_centroid is not None:
            speaker_centroids = speaker_centroid.reshape(1, -1).to(device, dtype=self._runtime_dtype())

        speaker_slot = "centroid" if speaker_centroids is not None else ("null" if use_null_speaker else "none")
        text_token, audio_feat, text_mask, audio_mask, spk_mask = self._build_inputs(
            text, ref_feat, prompt_feat, speaker_slot=speaker_slot
        )

        text_token = text_token.unsqueeze(0).to(device)
        text_mask = text_mask.unsqueeze(0).to(device, dtype=self._runtime_dtype())
        audio_feat = audio_feat.unsqueeze(0).to(device, dtype=self._runtime_dtype())
        audio_mask = audio_mask.unsqueeze(0).to(device, dtype=self._runtime_dtype())
        spk_mask = spk_mask.unsqueeze(0).to(device, dtype=self._runtime_dtype())

        target_text_length = len(self._tokenize(target_text))
        generation_max_len, retry_threshold_steps = _generation_retry_limits(
            target_text_length=target_text_length,
            min_len=min_len,
            max_len=max_len,
            retry_badcase_ratio_threshold=retry_badcase_ratio_threshold,
        )

        retry_badcase_times = 0
        best_badcase = None
        max_attempts = max(1, int(retry_badcase_max_times)) if retry_badcase else 1
        selected_info: Dict[str, Any] = {}
        ratio_text_length = max(1, int(target_text_length))
        for _attempt_idx in range(max_attempts):
            inference_result = self._inference(
                text_token,
                text_mask,
                audio_feat,
                audio_mask,
                min_len=min_len,
                max_len=generation_max_len,
                inference_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                noise_generator=noise_generator,
                speaker_centroids=speaker_centroids,
                spk_mask=spk_mask,
                duration_speech_units=duration_speech_units,
                stop_threshold=stop_threshold,
                stop_consecutive=stop_consecutive,
                collect_stop_probs=collect_stop_probs,
                force_length_steps=force_length_steps,
                duration_stop_policy=duration_stop_policy,
                use_duration_head_stop=use_duration_head_stop,
                duration_head_lower_ratio=duration_head_lower_ratio,
                duration_head_upper_ratio=duration_head_upper_ratio,
                remaining_guidance_strength=remaining_guidance_strength,
                remaining_stop_threshold=remaining_stop_threshold,
                stop_progress_source=stop_progress_source,
                duration_hazard_strength=duration_hazard_strength,
                duration_force_upper=duration_force_upper,
                return_info=return_info,
                streaming=streaming,
                streaming_prefix_len=streaming_prefix_len,
            )
            if streaming:
                with self.audio_vae.streaming_decode() as vae_dec:
                    for latent_pred, _, _ctx in inference_result:
                        decode_audio = vae_dec.decode_chunk(latent_pred.to(torch.float32))
                        yield decode_audio.squeeze(1).cpu()
                break
            else:
                inference_output = next_and_close(inference_result)
                if return_info:
                    latent_pred, pred_audio_feat, context_len, candidate_info = inference_output
                else:
                    latent_pred, pred_audio_feat, context_len = inference_output
                    candidate_info = {}
                if retry_badcase and pred_audio_feat.shape[0] > retry_threshold_steps:
                    if best_badcase is None or pred_audio_feat.shape[0] < best_badcase[1].shape[0]:
                        best_badcase = (latent_pred, pred_audio_feat, context_len, candidate_info)
                    print(
                        f"  Badcase detected, audio_text_ratio={pred_audio_feat.shape[0] / ratio_text_length}, retrying...",
                        file=sys.stderr,
                    )
                    retry_badcase_times += 1
                    continue
                selected_info = candidate_info
                break

        if not streaming and retry_badcase and retry_badcase_times >= max_attempts and best_badcase is not None:
            latent_pred, pred_audio_feat, context_len, selected_info = best_badcase
            print(
                "  Badcase retry limit reached; using shortest candidate "
                f"audio_text_ratio={pred_audio_feat.shape[0] / ratio_text_length}",
                file=sys.stderr,
            )

        if not streaming:
            if generation_seed is None:
                decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32))
            else:
                runtime_device = torch.device(device)
                fork_devices = [runtime_device.index or 0] if runtime_device.type == "cuda" else []
                with torch.random.fork_rng(devices=fork_devices):
                    torch.manual_seed(int(generation_seed) + 1_000_003)
                    decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32))
            decode_patch_len = self.patch_size * self._decode_chunk_size
            if context_len > 0:
                decode_audio = decode_audio[..., decode_patch_len * context_len :].squeeze(1).cpu()
            else:
                decode_audio = decode_audio.squeeze(1).cpu()
            if speed != 1.0:
                decode_audio = change_speed(decode_audio, speed, self.sample_rate)
            if return_info:
                selected_info = dict(selected_info)
                selected_info.update(
                    {
                        "target_text_length": int(target_text_length),
                        "min_len": int(min_len),
                        "max_len": int(generation_max_len),
                        "retry_threshold_steps": int(retry_threshold_steps),
                        "retry_count": int(retry_badcase_times),
                        "selected_retry_candidate_length": int(pred_audio_feat.shape[0]),
                        "generation_seed": int(generation_seed) if generation_seed is not None else None,
                    }
                )
                yield decode_audio, selected_info
            else:
                yield decode_audio

    # ------------------------------------------------------------------ #
    # Core AR loop
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def _inference(
        self,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        feat: torch.Tensor,
        feat_mask: torch.Tensor,
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
        noise_generator: Optional[torch.Generator] = None,
        speaker_centroids: Optional[torch.Tensor] = None,
        spk_mask: Optional[torch.Tensor] = None,
        duration_speech_units: Optional[int] = None,
        stop_threshold: float = 0.5,
        stop_consecutive: int = 1,
        collect_stop_probs: bool = False,
        force_length_steps: Optional[int] = None,
        duration_stop_policy: Optional[DurationStopPolicy] = None,
        use_duration_head_stop: bool = False,
        duration_head_lower_ratio: float = 0.9,
        duration_head_upper_ratio: float = 1.4,
        remaining_guidance_strength: float = 0.0,
        remaining_stop_threshold: float = 0.5,
        stop_progress_source: str = "speech_units",
        duration_hazard_strength: float = 1.0,
        duration_force_upper: bool = True,
        return_info: bool = False,
        streaming: bool = False,
        streaming_prefix_len: int = 4,
    ) -> Generator[
        Union[
            Tuple[torch.Tensor, Union[torch.Tensor, List[torch.Tensor]], int],
            Tuple[torch.Tensor, Union[torch.Tensor, List[torch.Tensor]], int, Dict[str, Any]],
        ],
        None,
        None,
    ]:
        device = self._runtime_device()
        dtype = self._runtime_dtype()
        text = text.to(device)
        text_mask = text_mask.to(device, dtype=dtype)
        feat = feat.to(device, dtype=dtype)
        feat_mask = feat_mask.to(device, dtype=dtype)
        if speaker_centroids is not None:
            speaker_centroids = speaker_centroids.to(device, dtype=dtype)
        if spk_mask is not None:
            spk_mask = spk_mask.to(device, dtype=dtype)
        B, T, P, D = feat.shape

        feat_locenc = self.feat_encoder(feat)  # [b, t, h_enc]
        feat_embed_tslm = self.enc_to_tslm_proj(feat_locenc)
        feat_embed_lm = self.enc_to_lm_proj(feat_locenc)
        feat_embed_tslm, feat_embed_lm = self._apply_ref_audio_bottleneck(
            text,
            feat_mask,
            feat_embed_tslm,
            feat_embed_lm,
        )

        text_embed = self.base_lm.embed_tokens(text)
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed_tslm
        combined_embed = self._inject_speaker(combined_embed, speaker_centroids, spk_mask)
        speaker_vox_bias, speaker_dit_bias = self._speaker_step_biases(
            speaker_centroids,
            spk_mask,
            dtype=dtype,
        )
        speaker_residual_bias = self._speaker_residual_bias(
            speaker_centroids,
            spk_mask,
            dtype=dtype,
        )

        prefix_feat_cond = feat[:, -1, ...]  # b, p, d
        curr_embed = None

        # Streaming context patches (continuation modes only)
        continuation_present = feat_mask[:, -1] > 0
        has_continuation_audio = bool(continuation_present[0].item())
        context_len = 0
        if has_continuation_audio:
            audio_indices = feat_mask.squeeze(0).nonzero(as_tuple=True)[0]
            context_len = min(streaming_prefix_len - 1, len(audio_indices))
            last_audio_indices = audio_indices[-context_len:]
            pred_feat_seq = list(feat[:, last_audio_indices, :, :].split(1, dim=1))
        else:
            pred_feat_seq = []

        # --- TSLM prefill (Barbet stepwise cache) --- #
        barbet_hidden_seq, tslm_state = self.base_lm.prefill(combined_embed)
        tslm_hidden_seq = self.tslm_adapter(barbet_hidden_seq)

        duration_pred_steps = None
        stop_progress_target_steps = None
        if duration_speech_units is not None:
            speech_units = max(1, int(duration_speech_units))
            _, duration_pred_steps = self._duration_prediction(
                tslm_hidden_seq,
                text,
                speech_units,
            )
            if stop_progress_source == "duration_head":
                stop_progress_target_steps = duration_pred_steps
            if use_duration_head_stop and force_length_steps is None:
                duration_stop_policy = DurationStopPolicy.for_predicted_steps(
                    float(duration_pred_steps[0].detach().cpu().item()),
                    speech_units=speech_units,
                    lower_ratio=duration_head_lower_ratio,
                    upper_ratio=duration_head_upper_ratio,
                    hazard_strength=duration_hazard_strength,
                    force_upper=duration_force_upper,
                )

        enc_outputs = (
            self.fsq_layer(tslm_hidden_seq) * feat_mask.unsqueeze(-1) + tslm_hidden_seq * text_mask.unsqueeze(-1)
        )
        enc_outputs = self._apply_continuation_adapter(
            enc_outputs,
            continuation_present,
            feat_mask > 0,
        )
        lm_hidden = self._add_step_bias(enc_outputs[:, -1, :], speaker_vox_bias)

        # --- RALM prefill (MiniCPM static KV cache) --- #
        residual_enc_inputs = self.fusion_concat_proj(
            torch.cat((enc_outputs, feat_mask.unsqueeze(-1) * feat_embed_lm), dim=-1)
        )
        residual_enc_outputs, residual_kv_cache_tuple = self.residual_lm(
            inputs_embeds=residual_enc_inputs,
            is_causal=True,
        )
        self.residual_lm.kv_cache.fill_caches(residual_kv_cache_tuple)
        residual_hidden = residual_enc_outputs[:, -1, :]

        stop_hits = 0
        raw_stop_hits = 0
        stop_step = None
        stop_raw_step = None
        stop_selected_step = None
        stop_probs: List[float] = []
        duration_guidance_biases: List[float] = []
        duration_adjusted_stop_probs: List[float] = []
        remaining_log_predictions: List[float] = []
        remaining_pred_steps: List[float] = []
        remaining_prior_steps: List[Optional[float]] = []
        remaining_guided_stop_probs: List[float] = []
        remaining_guidance_biases: List[float] = []
        blocked_early_stop_count = 0
        final_guidance_bias = 0.0
        final_relative_position = None
        stop_reason = "max_len"
        generated_steps = 0
        hard_max_len = min(int(max_len), int(force_length_steps)) if force_length_steps is not None else int(max_len)
        for i in tqdm(range(hard_max_len)):
            dit_hidden_1 = self.lm_to_dit_proj(lm_hidden)  # [b, h_dit]
            residual_hidden_for_dit = self._add_step_bias(
                residual_hidden,
                speaker_residual_bias,
            )
            dit_hidden_2 = self.res_to_dit_proj(residual_hidden_for_dit)  # [b, h_dit]
            dit_hidden = torch.cat((dit_hidden_1, dit_hidden_2), dim=-1)
            dit_hidden = self._add_step_bias(dit_hidden, speaker_dit_bias)
            continuation_dit_ramp_steps = max(0, int(self.config.continuation_dit_ramp_steps))
            continuation_dit_scale = (
                min(1.0, i / float(continuation_dit_ramp_steps))
                if continuation_dit_ramp_steps > 0
                else 1.0
            )
            dit_hidden = self._apply_continuation_dit_adapter(
                dit_hidden,
                continuation_present,
                torch.full(
                    (dit_hidden.shape[0],),
                    continuation_dit_scale,
                    device=dit_hidden.device,
                    dtype=dit_hidden.dtype,
                ),
            )

            initial_noise = None
            if noise_generator is not None:
                initial_noise = torch.randn(
                    (B, self.feat_decoder.in_channels, self.patch_size),
                    device=dit_hidden.device,
                    dtype=dit_hidden.dtype,
                    generator=noise_generator,
                )
            pred_feat = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                n_timesteps=inference_timesteps,
                cfg_value=cfg_value,
                initial_noise=initial_noise,
            ).transpose(1, 2)  # [b, p, d]

            curr_locenc = self.feat_encoder(pred_feat.unsqueeze(1))  # b, 1, h_enc
            curr_embed_tslm = self.enc_to_tslm_proj(curr_locenc)
            curr_embed_lm = self.enc_to_lm_proj(curr_locenc)
            curr_embed = curr_embed_tslm  # naming parity with VoxCPM2

            pred_feat_seq.append(pred_feat.unsqueeze(1))  # b, 1, p, d
            prefix_feat_cond = pred_feat
            generated_steps += 1

            if streaming:
                feat_pred = rearrange(pred_feat.unsqueeze(1), "b t p d -> b d (t p)", b=B, p=self.patch_size)
                yield feat_pred, pred_feat_seq, context_len
                if len(pred_feat_seq) > streaming_prefix_len:
                    pred_feat_seq = pred_feat_seq[-streaming_prefix_len:]

            stop_hidden = self._stop_context_hidden(lm_hidden, residual_hidden)
            stop_prob = float(
                torch.softmax(
                    self._stop_logits(
                        stop_hidden,
                        generated_steps=generated_steps,
                        speech_units=duration_speech_units,
                        progress_target_steps=stop_progress_target_steps,
                    ).float(),
                    dim=-1,
                )[0, 1]
                .detach()
                .cpu()
                .item()
            )
            selected_stop_prob = stop_prob
            if return_info or collect_stop_probs or float(remaining_guidance_strength) > 0.0:
                if duration_pred_steps is None:
                    remaining_log_tensor = self._remaining_log_prediction(stop_hidden)
                    remaining_prior_step = None
                else:
                    emitted_steps = torch.full_like(duration_pred_steps, float(generated_steps))
                    remaining_log_tensor = self._remaining_log_prediction(
                        stop_hidden,
                        emitted_steps=emitted_steps,
                        total_steps_prior=duration_pred_steps.detach(),
                    )
                    remaining_prior_step = float(
                        torch.clamp(duration_pred_steps.detach() - emitted_steps, min=0.0)[0]
                        .cpu()
                        .item()
                    )
                remaining_log_prediction = float(remaining_log_tensor.detach().cpu().item())
                selected_stop_prob, remaining_guidance_bias = _remaining_guided_stop_probability(
                    stop_prob,
                    remaining_log_prediction=remaining_log_prediction,
                    strength=float(remaining_guidance_strength),
                    stop_remaining_steps=float(remaining_stop_threshold),
                )
                remaining_log_predictions.append(remaining_log_prediction)
                remaining_prior_steps.append(remaining_prior_step)
                remaining_pred_steps.append(
                    math.expm1(
                        min(max(remaining_log_prediction, 0.0), math.log1p(10000.0))
                    )
                )
                remaining_guided_stop_probs.append(selected_stop_prob)
                remaining_guidance_biases.append(remaining_guidance_bias)
            if collect_stop_probs:
                stop_probs.append(stop_prob)

            stop_eligible = i > min_len
            raw_stop_hits, raw_should_stop = _stop_hysteresis_update(
                stop_prob,
                threshold=float(stop_threshold),
                consecutive_required=int(stop_consecutive),
                consecutive_hits=raw_stop_hits,
                eligible=stop_eligible,
            )
            if raw_should_stop and stop_raw_step is None:
                stop_raw_step = generated_steps

            if force_length_steps is not None or duration_stop_policy is None:
                stop_hits, should_stop, resolved_stop_reason = _generation_stop_update(
                    selected_stop_prob,
                    threshold=float(stop_threshold),
                    consecutive_required=int(stop_consecutive),
                    consecutive_hits=stop_hits,
                    eligible=stop_eligible,
                    generated_steps=generated_steps,
                    force_length_steps=force_length_steps,
                )
            else:
                stop_hits, should_stop, resolved_stop_reason, duration_decision = (
                    _duration_guided_stop_update(
                        selected_stop_prob,
                        policy=duration_stop_policy,
                        threshold=float(stop_threshold),
                        consecutive_required=int(stop_consecutive),
                        consecutive_hits=stop_hits,
                        eligible=stop_eligible,
                        generated_steps=generated_steps,
                    )
                )
                final_guidance_bias = duration_decision.logit_bias
                final_relative_position = duration_decision.relative_position
                if collect_stop_probs:
                    duration_guidance_biases.append(duration_decision.logit_bias)
                    duration_adjusted_stop_probs.append(duration_decision.adjusted_probability)
                if raw_should_stop and duration_decision.block_stop:
                    blocked_early_stop_count += 1
            if should_stop:
                if resolved_stop_reason == "stop_hysteresis":
                    stop_step = generated_steps
                stop_selected_step = generated_steps
                stop_reason = str(resolved_stop_reason)
                break

            barbet_step_hidden = self.base_lm.forward_step(curr_embed[:, 0, :], tslm_state)
            lm_hidden = self.fsq_layer(self.tslm_adapter(barbet_step_hidden))
            lm_hidden = self._apply_continuation_adapter(lm_hidden, continuation_present)
            lm_hidden = self._add_step_bias(lm_hidden, speaker_vox_bias)

            curr_residual_input = self.fusion_concat_proj(torch.cat((lm_hidden, curr_embed_lm[:, 0, :]), dim=-1))
            residual_hidden = self.residual_lm.forward_step(
                curr_residual_input,
                torch.tensor([self.residual_lm.kv_cache.step()], device=curr_residual_input.device),
            ).clone()

        if not streaming:
            pred_feat_seq = torch.cat(pred_feat_seq, dim=1)  # b, t, p, d
            feat_pred = rearrange(pred_feat_seq, "b t p d -> b d (t p)", b=B, p=self.patch_size)
            generated_feat = pred_feat_seq[:, context_len:, :, :].squeeze(0).cpu()
            duration_bounds = duration_stop_policy.bounds if duration_stop_policy is not None else None
            info = {
                "generated_steps": int(generated_steps),
                "context_len": int(context_len),
                "stop_step": int(stop_step) if stop_step is not None else None,
                "stop_raw_step": int(stop_raw_step) if stop_raw_step is not None else None,
                "stop_selected_step": (
                    int(stop_selected_step) if stop_selected_step is not None else None
                ),
                "stop_probs": stop_probs if collect_stop_probs else None,
                "remaining_log_predictions": remaining_log_predictions,
                "remaining_pred_steps": remaining_pred_steps,
                "remaining_prior_steps": remaining_prior_steps,
                "remaining_guided_stop_probs": remaining_guided_stop_probs,
                "remaining_guidance_biases": remaining_guidance_biases,
                "remaining_guidance_strength": float(remaining_guidance_strength),
                "remaining_stop_threshold": float(remaining_stop_threshold),
                "stop_reason": stop_reason,
                "duration_prior_lower": int(duration_bounds.lower) if duration_bounds is not None else None,
                "duration_prior_median": int(duration_bounds.median) if duration_bounds is not None else None,
                "duration_prior_upper": int(duration_bounds.upper) if duration_bounds is not None else None,
                "blocked_early_stop_count": int(blocked_early_stop_count),
                "duration_guidance_bias": float(final_guidance_bias),
                "duration_guidance_biases": duration_guidance_biases if collect_stop_probs else None,
                "duration_adjusted_stop_probs": (
                    duration_adjusted_stop_probs if collect_stop_probs else None
                ),
                "duration_prior_relative_position": final_relative_position,
                "duration_speech_units": (
                    int(duration_speech_units) if duration_speech_units is not None else None
                ),
                "duration_pred_steps": (
                    float(duration_pred_steps[0].detach().cpu().item())
                    if duration_pred_steps is not None
                    else None
                ),
                "stop_progress_scale": float(self.stop_progress_scale.detach().float().cpu().item()),
                "stop_progress_bias": float(self.stop_progress_bias.detach().float().cpu().item()),
                "stop_progress_source": stop_progress_source,
                "stop_progress_target_steps": (
                    float(stop_progress_target_steps[0].detach().float().cpu().item())
                    if stop_progress_target_steps is not None
                    else None
                ),
            }
            if return_info:
                yield feat_pred, generated_feat, context_len, info
            else:
                yield feat_pred, generated_feat, context_len

    def inference(self, *args, **kwargs) -> Tuple[torch.Tensor, torch.Tensor]:
        feat_pred, generated_feat, _ = next_and_close(self._inference(*args, streaming=False, **kwargs))
        return feat_pred, generated_feat

    # ------------------------------------------------------------------ #
    # Checkpoint I/O (BlueMagpie's own format)
    # ------------------------------------------------------------------ #
    def save_pretrained(self, path: str):
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as f:
            f.write(self.config.model_dump_json(indent=2))
        state = {k: v for k, v in self.state_dict().items() if not k.startswith("audio_vae.")}
        torch.save(state, os.path.join(path, "pytorch_model.bin"))
        if self.audio_vae is not None:
            torch.save(self.audio_vae.state_dict(), os.path.join(path, "audiovae.pth"))
        if self.text_tokenizer is not None and hasattr(self.text_tokenizer, "save_pretrained"):
            self.text_tokenizer.save_pretrained(path)

    @classmethod
    def from_local(
        cls,
        path: str,
        tokenizer=None,
        training: bool = False,
        device: str | None = None,
    ) -> "BlueMagpieModel":
        from bluemagpie._vendor.voxcpm.modules.audiovae import AudioVAEV2

        with open(os.path.join(path, "config.json"), "r", encoding="utf-8") as f:
            config = BlueMagpieConfig.model_validate_json(f.read())

        if tokenizer is None:
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(path)
            except Exception:
                tokenizer = None

        audio_vae = AudioVAEV2(config=config.audio_vae_config) if config.audio_vae_config else AudioVAEV2()
        vae_path = os.path.join(path, "audiovae.pth")
        if os.path.exists(vae_path):
            vae_state = torch.load(vae_path, map_location="cpu", weights_only=True)
            audio_vae.load_state_dict(vae_state.get("state_dict", vae_state))

        model = cls(config, tokenizer, audio_vae, device=device)
        state = torch.load(os.path.join(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("audio_vae.")]
        # Optional modules added after the V1 release. They are zero-initialized
        # (or gated by a zero gate), so leaving them at init is a no-op.
        missing = [k for k in missing if not k.startswith(_ZERO_INIT_OPTIONAL_KEYS)]
        if missing or unexpected:
            print(f"[bluemagpie] missing keys: {missing[:8]}... unexpected: {unexpected[:8]}...", file=sys.stderr)

        if not training:
            model = model.to(get_dtype(model.config.dtype))
        model.audio_vae = model.audio_vae.to(torch.float32)
        return model.to(model.device).eval() if not training else model.to(model.device)
