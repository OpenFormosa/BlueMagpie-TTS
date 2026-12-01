from bluemagpie.text_normalization import normalize_tts_eval_text, normalize_tts_text


def test_normalize_tts_text_canonicalizes_cjk_punctuation():
    text = "  這是 AI TTS code switching 測試!!! 明天, meeting 取消一次...  "

    assert normalize_tts_text(text) == "這是 AI TTS code switching 測試！明天，meeting 取消一次。"


def test_normalize_tts_text_preserves_english_punctuation_without_cjk():
    text = "The meeting, again, is at 3.30 p.m. Wait!!!"

    assert normalize_tts_text(text) == "The meeting, again, is at 3.30 p.m. Wait!"


def test_normalize_tts_text_preserves_numeric_separators():
    text = "版本 1.0、價格 1,000 元"

    assert normalize_tts_text(text) == "版本 1.0、價格 1,000 元"


def test_normalize_tts_text_collapses_mixed_sentence_endings():
    assert normalize_tts_text("測試？？！！") == "測試？"


def test_normalize_tts_text_expands_bopomofo_to_spoken_traditional_chinese():
    assert normalize_tts_text("ㄅㄆㄇ 注音符號測試，到這裡結束。") == "波坡摸 注音符號測試，到這裡結束。"


def test_normalize_tts_text_drops_bopomofo_tone_marks():
    assert normalize_tts_text("ㄅˇ ㄆˋ 測試") == "波 坡 測試"


def test_normalize_tts_eval_text_maps_bopomofo_asr_romanization_in_context():
    assert normalize_tts_eval_text("POPO 摸注音符號測試，到這裡結束。") == "波坡摸注音符號測試，到這裡結束。"


def test_normalize_tts_eval_text_does_not_rewrite_unrelated_english():
    assert normalize_tts_eval_text("popomo project demo") == "popomo project demo"
