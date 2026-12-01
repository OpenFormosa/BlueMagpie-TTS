import json

from bluemagpie.prompt_transcript import (
    clean_transcript,
    describe_speaker_with_moss_audio,
    remove_recording_quality_phrases,
    transcribe_prompt_with_moss_audio,
    transcribe_with_moss_audio_chat,
    transcribe_with_moss_audio_generate,
)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


def test_clean_transcript_removes_reasoning_and_prefix():
    raw = "<think>\ninternal\n</think>\n\n逐字稿： \"明天 meeting 取消。\""
    assert clean_transcript(raw) == "明天 meeting 取消。"


def test_clean_transcript_removes_standalone_think_tags():
    raw = "</think>\n\n轉錄： 這是一段測試。"
    assert clean_transcript(raw) == "這是一段測試。"


def test_moss_generate_request_and_extract(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["timeout"] = timeout
        seen["body"] = json.loads(request.data.decode("utf-8"))
        return _Response({"text": "<think>\n</think>\n\n转录： 这是测试。"})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    text = transcribe_with_moss_audio_generate(
        "prompt.wav",
        "http://localhost:30000",
        instruction="請只轉錄。",
        timeout_sec=3.0,
        max_new_tokens=128,
    )

    assert text == "这是测试。"
    assert seen["url"] == "http://localhost:30000/generate"
    assert seen["timeout"] == 3.0
    assert seen["body"]["audio_data"] == "prompt.wav"
    assert seen["body"]["text"] == "請只轉錄。"
    assert seen["body"]["sampling_params"]["temperature"] == 0.0
    assert seen["body"]["sampling_params"]["max_new_tokens"] == 128


def test_moss_chat_request_and_extract(monkeypatch):
    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["body"] = json.loads(request.data.decode("utf-8"))
        return _Response({"choices": [{"message": {"content": "Transcription: test one two"}}]})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    text = transcribe_with_moss_audio_chat("prompt.wav", "http://localhost:30000", instruction="ASR")

    assert text == "test one two"
    assert seen["url"] == "http://localhost:30000/v1/chat/completions"
    content = seen["body"]["messages"][0]["content"]
    assert content[0]["audio_url"]["url"] == "prompt.wav"
    assert content[1]["text"] == "ASR"


def test_prompt_transcript_converts_after_moss(monkeypatch):
    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.transcribe_with_moss_audio_generate",
        lambda *args, **kwargs: "这是测试。",
    )
    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.to_traditional_chinese",
        lambda text, config="s2twp": f"{config}:{text.replace('这', '這')}",
    )

    text = transcribe_prompt_with_moss_audio("prompt.wav", "http://localhost:30000", opencc_config="s2t")

    assert text == "s2t:這是测试。"


def test_speaker_description_converts_after_moss(monkeypatch):
    seen = {}

    def fake_generate(audio_path, base_url, **kwargs):
        seen["audio_path"] = audio_path
        seen["base_url"] = base_url
        seen["instruction"] = kwargs["instruction"]
        return "这是一位语速偏慢、音色清晰的台湾男声。"

    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.transcribe_with_moss_audio_generate",
        fake_generate,
    )
    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.to_traditional_chinese",
        lambda text, config="s2twp": f"{config}:{text.replace('这', '這').replace('语', '語')}",
    )

    text = describe_speaker_with_moss_audio(
        "speaker.wav",
        "http://localhost:30000",
        instruction="描述說話者",
        opencc_config="s2t",
    )

    assert text == "s2t:這是一位語速偏慢、音色清晰的台湾男声"
    assert seen == {
        "audio_path": "speaker.wav",
        "base_url": "http://localhost:30000",
        "instruction": "描述說話者",
    }


def test_speaker_description_removes_recording_quality(monkeypatch):
    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.transcribe_with_moss_audio_generate",
        lambda *args, **kwargs: "一位語速偏慢、音色清晰的台灣男聲，錄音品質乾淨，背景噪音很低。",
    )
    monkeypatch.setattr(
        "bluemagpie.prompt_transcript.to_traditional_chinese",
        lambda text, config="s2twp": text,
    )

    text = describe_speaker_with_moss_audio("speaker.wav", "http://localhost:30000")

    assert text == "一位語速偏慢、音色清晰的台灣男聲"
    assert "錄音" not in text
    assert "背景噪音" not in text


def test_remove_recording_quality_phrases_keeps_voice_description():
    text = remove_recording_quality_phrases(
        "一位聲音明亮的華語女聲，收音清楚，語速中等，麥克風距離穩定。"
    )

    assert text == "一位聲音明亮的華語女聲，語速中等"
