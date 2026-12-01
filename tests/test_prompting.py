from bluemagpie import format_speaker_prompt_text


def test_format_speaker_prompt_text_serializes_description_and_transcript():
    assert (
        format_speaker_prompt_text("明天 meeting 取消。", "語速中等、音色清楚。")
        == "聲音描述：語速中等、音色清楚。\n逐字稿：明天 meeting 取消。"
    )


def test_format_speaker_prompt_text_empty_prompt_keeps_transcript():
    assert format_speaker_prompt_text("只合成逐字稿。", "") == "只合成逐字稿。"
