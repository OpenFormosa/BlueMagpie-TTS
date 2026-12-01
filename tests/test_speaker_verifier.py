import importlib.util
from types import SimpleNamespace

import numpy as np
import torch

from bluemagpie import LatentSpeakerVerifier, latent_target_mask
from tiny_models import StubVAE


def test_latent_speaker_verifier_outputs_normalized_embeddings(tmp_path):
    verifier = LatentSpeakerVerifier(8, hidden_dim=16, embedding_dim=6, num_blocks=2)
    latent = torch.randn(3, 8, 20)
    mask = torch.ones(3, 20, dtype=torch.bool)
    mask[1, 12:] = False

    embeddings = verifier(latent, mask)

    assert embeddings.shape == (3, 6)
    torch.testing.assert_close(embeddings.norm(dim=-1), torch.ones(3), atol=1e-5, rtol=1e-5)

    path = tmp_path / "verifier.pt"
    torch.save(verifier.checkpoint_payload(), path)
    loaded = LatentSpeakerVerifier.from_checkpoint(path)
    torch.testing.assert_close(loaded(latent, mask), embeddings)


def test_latent_target_mask_expands_patch_positions():
    loss_mask = torch.tensor([[0, 1, 1, 0]], dtype=torch.float32)
    mask = latent_target_mask(loss_mask, latent_length=8, patch_size=2)
    assert mask.tolist() == [[False, False, True, True, True, True, False, False]]


def test_verifier_ignores_non_target_latent_values():
    verifier = LatentSpeakerVerifier(4, hidden_dim=8, embedding_dim=6, num_blocks=2)
    mask = torch.tensor([[False, False, True, True, True, False]])
    first = torch.randn(1, 4, 6)
    second = first.clone()
    second[:, :, ~mask[0]] = 1000.0

    torch.testing.assert_close(verifier(first, mask), verifier(second, mask))
