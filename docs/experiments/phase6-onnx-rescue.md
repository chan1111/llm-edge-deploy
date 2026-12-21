# Phase 6 Workstream D：歷史檔名

`docs/experiments/phase6-onnx-rescue.md` 這個檔名是歷史名稱。
留著只為了舊連結。這裡的工作是 export 適應，不是救援。

MobileLLM-R1 的 RoPE 改成實數運算，ONNX 才能 lower
一張不含 complex tensor 的圖。代數上是同一個旋轉。
未改寫的 modeling 仍然失敗。

紀錄在 `docs/experiments/phase6-onnx-real-rope.md`。

量測沒有刪。`results/phase6-onnx-rescue-r1.json` 的檔名也是歷史名稱。
腳本：`export/onnx/export_r1_real_rope.py`
已棄用轉接：`export/onnx/rescue_r1_rope.py`
匯出的圖是 fp32、約 3.80 GB、沒有 KV cache。
