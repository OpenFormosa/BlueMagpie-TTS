"""Frozen latent-space speaker verifier used by speaker recovery stages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from torch import nn
from torch.nn import functional as F


class LatentSpeakerVerifier(nn.Module):
    """Map AudioVAE latents ``[B, D, L]`` to normalized speaker embeddings."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_dim: int = 256,
        embedding_dim: int = 192,
        num_blocks: int = 3,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)
        self.num_blocks = int(num_blocks)

        self.input_proj = nn.Conv1d(self.input_dim, self.hidden_dim, kernel_size=3, padding=1)
        blocks = []
        for idx in range(self.num_blocks):
            dilation = 2**idx
            blocks.extend(
                [
                    nn.Conv1d(
                        self.hidden_dim,
                        self.hidden_dim,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                    ),
                    nn.GroupNorm(1, self.hidden_dim),
                    nn.SiLU(),
                ]
            )
        self.blocks = nn.Sequential(*blocks)
        self.attention = nn.Conv1d(self.hidden_dim, 1, kernel_size=1)
        self.output = nn.Linear(self.hidden_dim * 2, self.embedding_dim)

    def forward(self, latent: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if latent.dim() != 3:
            raise ValueError(f"latent must be [B, D, L], got {tuple(latent.shape)}")
        if latent.size(1) != self.input_dim:
            raise ValueError(f"expected latent dim {self.input_dim}, got {latent.size(1)}")

        if mask is None:
            valid = torch.ones(
                (latent.size(0), latent.size(2)),
                device=latent.device,
                dtype=torch.bool,
            )
        else:
            valid = mask.to(device=latent.device, dtype=torch.bool)
            if valid.shape != (latent.size(0), latent.size(2)):
                raise ValueError(
                    f"mask must be {(latent.size(0), latent.size(2))}, got {tuple(valid.shape)}"
                )
            empty = ~valid.any(dim=1)
            if bool(empty.any()):
                valid = valid.clone()
                valid[empty] = True

        latent_input = latent.float() * valid.unsqueeze(1).to(dtype=torch.float32)
        hidden = self.input_proj(latent_input)
        hidden = hidden + self.blocks(hidden)

        scores = self.attention(hidden).squeeze(1)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        mean = torch.sum(hidden * weights.unsqueeze(1), dim=-1)
        variance = torch.sum((hidden - mean.unsqueeze(-1)).square() * weights.unsqueeze(1), dim=-1)
        pooled = torch.cat((mean, torch.sqrt(variance.clamp_min(1.0e-6))), dim=-1)
        return F.normalize(self.output(pooled), dim=-1)

    def checkpoint_payload(self) -> dict[str, Any]:
        return {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "embedding_dim": self.embedding_dim,
            "num_blocks": self.num_blocks,
        }

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> "LatentSpeakerVerifier":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        if not isinstance(blob, Mapping) or "state_dict" not in blob:
            raise ValueError(f"invalid latent speaker verifier checkpoint: {path}")
        model = cls(
            int(blob["input_dim"]),
            hidden_dim=int(blob.get("hidden_dim", 256)),
            embedding_dim=int(blob.get("embedding_dim", 192)),
            num_blocks=int(blob.get("num_blocks", 3)),
        )
        model.load_state_dict(blob["state_dict"], strict=True)
        return model


def latent_target_mask(loss_mask: torch.Tensor, latent_length: int, patch_size: int) -> torch.Tensor:
    """Expand patch-level target masks to AudioVAE latent-frame masks."""

    mask = loss_mask.to(dtype=torch.bool).repeat_interleave(max(1, int(patch_size)), dim=1)
    if mask.size(1) < latent_length:
        mask = F.pad(mask, (0, latent_length - mask.size(1)), value=False)
    return mask[:, :latent_length]
