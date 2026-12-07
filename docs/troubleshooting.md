# 疑難排解


**下載模型時出現 `Token is required (token=True), but no token found`**

模型是公開的，下載**不需要** token。若你參考的範例含有 `snapshot_download(..., token=True)`，把 `token=True` 拿掉即可；或先執行 `huggingface-cli login` 登入。

**`pip install -e .` 安裝失敗**

先確認 Python 版本：本套件支援 **3.10–3.12**，Python 3.13（含以上）目前不支援。另外相依要求 `numpy>=1.26,<2.4`，若既有環境的 numpy 版本衝突，建議建立乾淨的虛擬環境安裝。

**聲音複製（`reference_wav_path`）的輸出內容錯誤、像在亂講話**

請確認使用的是 `step_0006000`（2026-07）之後的 checkpoint，更早的 checkpoint 不支援這條路徑。重新執行 `snapshot_download("OpenFormosa/BlueMagpie-TTS")` 會自動更新到最新版。另外，參考音檔請提供 3 秒以上的乾淨人聲。

**較新版 transformers（5.x）的 tokenizer 載入**

上面的範例都直接從 `tokenizer.json` 載入 tokenizer 再傳給 `from_local`，因此在 transformers 5.x 也能正常運作，不需額外處理（模型只用到 tokenizer 的 `encode`）。

若你改用 `from_local` 的自動載入（不傳入 `tokenizer`），在 transformers 5.x 可能會失敗。解析 `tokenizer_config.json` 時會出現

```
TypeError: ..._patch_mistral_regex() got multiple values for keyword argument 'fix_mistral_regex'
```

或載入看似成功、但呼叫 `generate()` 時才報 `ValueError: No tokenizer attached to BlueMagpieModel`。遇到時改回上面範例的明確載入方式即可。

**講話太快**

在 `generate()` 加上 `speed`，例如 `model.generate(target_text="...", speed=0.85)`。小於 1 變慢，大於 1 變快，範圍 0.5–2.0。它在合成後做時間伸縮，只改速度、不改音高。已經合成好的音檔也可以用 `bluemagpie.change_speed(audio, 0.85, model.sample_rate)` 調整。

**載入時出現 `[bluemagpie] missing keys: ... unexpected: ['stop_context_gate', ...]`**

這代表程式比權重舊。2026-12-01 之前的程式不認得權重裡的語者閘門、停止判斷與長度預測參數，載入時會略過它們，合成品質會變差，講話也容易偏快。請 `git pull` 後重新 `pip install -e .`。更新後就不會再出現這行訊息。

**長句的後段有些字不見了**

一次合成太長的段落時，模型可能跳過後面的字（#10）。2026-12-07 起，PyTorch 版的 `generate()` 與 `generate_streaming()` 會自動處理：文字超過 `max_chars`（預設 80 字）時，先在句號、問號、驚嘆號、分號切開，逐段合成，再用短暫停頓接起來。請 `git pull` 後重新 `pip install -e .`。

- 每段的字數上限可以調整，例如 `max_chars=60`；設 `max_chars=None` 會關閉切句。
- 只有逗號、沒有句號的長句，會在最後一個逗號切開。
- 中文標點請盡量用全形或保留句號，切句才會落在句子之間。半形的 `,` 與 `.` 會先轉成全形，也能正常切開。
- MLX 版（`mlx_generate_streaming`）目前不會自動切句，請先自己切句再逐句合成。

[回到 README](../README.md)
