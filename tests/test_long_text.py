"""Long text is synthesized sentence by sentence (issue #10)."""

import torch
from tiny_models import StubVAE, tiny_config

from bluemagpie import BlueMagpieModel
from bluemagpie.long_text import split_text_for_tts

ISSUE_10 = (
    "為了因應不斷成長的印表機及多功能事務機的市場需求,虹光致力於雷射印表機及多功能事務機的研發已超過12年."
    "2014年,虹光完成雷射印表機(AP510系列)的開發,並成為台灣第一個成功研發及製造印表機的廠商.2016年底"
)


def _model(monkeypatch, calls):
    cfg = tiny_config()
    model = BlueMagpieModel(cfg, tokenizer=None, audio_vae=StubVAE(latent_dim=cfg.feat_dim), device="cpu")

    def fake_generate(target_text, *args, streaming=False, return_info=False, speed=1.0, **kwargs):
        calls.append({"text": target_text, "speed": speed, **kwargs})
        audio = torch.ones(1, 100 * len(target_text))
        if streaming:
            yield audio[:, :50]
            yield audio[:, 50:]
        elif return_info:
            yield audio, {"target_text_length": len(target_text)}
        else:
            yield audio

    monkeypatch.setattr(model, "_generate", fake_generate)
    return model


def test_split_keeps_every_character_and_respects_limit():
    chunks = split_text_for_tts("第一句話。第二句話比較長一點！第三句？", max_chars=10)
    assert "".join(chunks) == "第一句話。第二句話比較長一點！第三句？"
    assert all(len(c) <= 10 for c in chunks)


def test_short_text_is_one_pass(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    model.generate(target_text="今天天氣真好。", cfg_value=2.0)
    assert [c["text"] for c in calls] == ["今天天氣真好。"]
    assert calls[0]["cfg_value"] == 2.0


def test_long_text_is_split_and_joined(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    audio = model.generate(target_text=ISSUE_10, cfg_value=2.0, generation_seed=3)
    texts = [c["text"] for c in calls]
    assert len(texts) > 1
    assert all(len(t) <= 80 for t in texts)
    assert "".join(texts).endswith("2016年底")
    assert all(c["cfg_value"] == 2.0 and c["generation_seed"] == 3 for c in calls)
    speech = sum(100 * len(t) for t in texts)
    assert audio.shape[0] == 1 and audio.shape[-1] > speech  # pauses between chunks


def test_long_text_split_can_be_turned_off(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    model.generate(ISSUE_10, max_chars=None)
    assert len(calls) == 1


def test_speed_is_applied_once_after_joining(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    normal = model.generate(target_text=ISSUE_10)
    slow = model.generate(target_text=ISSUE_10, speed=0.5)
    assert all(c["speed"] == 1.0 for c in calls)
    assert slow.shape[-1] == round(normal.shape[-1] / 0.5)


def test_return_info_lists_chunks(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    _audio, info = model.generate(target_text=ISSUE_10, return_info=True)
    assert info["chunk_texts"] == [c["text"] for c in calls]
    assert len(info["chunks"]) == len(calls)


def test_streaming_splits_too(monkeypatch):
    calls = []
    model = _model(monkeypatch, calls)
    pieces = list(model.generate_streaming(target_text=ISSUE_10))
    assert len(calls) > 1
    assert len(pieces) == 3 * len(calls) - 1  # two pieces per chunk plus one pause between chunks
