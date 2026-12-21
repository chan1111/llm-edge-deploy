# Phase 6 Workstream D：MobileLLM-R1 real-valued RoPE（ONNX export 適應）

日期：2026-12-17。狀態：export 適應完成。未改寫的 modeling 仍然 export 失敗。
本檔取代歷史檔名 `docs/experiments/phase6-onnx-rescue.md`。

原始數據：`results/phase6-onnx-rescue-r1.json`（檔名是歷史名稱，內容是這次量測）。
腳本：`export/onnx/export_r1_real_rope.py`
（已棄用轉接：`export/onnx/rescue_r1_rope.py`）。不含權重。
權重與 .onnx 都在 gitignore 的 `models/` 下（gated FAIR NC，不散布）。

一句話結論：**這是 export 適應，讓 ONNX 能 lower 一張不含 complex tensor
的圖；代數上是同一個旋轉。未改寫的 modeling 仍然失敗。匯出的圖是
fp32 3.80 GB、沒有 KV cache，不是 ExecuTorch 8da4w .pte 的部署競爭者。**
這不是對本 repo 送出的 bug 的救援，也不是「ONNX 失敗」是假的證明。

## 思考

Phase 2 的失敗紀錄仍然成立：未改寫的模型，dynamo exporter 死在
complex-valued `freqs_cis` 的 `aten.unsqueeze` 無 ONNX decomposition；
legacy 死於 `unordered_map::at`。ONNX 型別系統沒有 complex，圖裡不能有
complex tensor。

complex RoPE 是旋轉。interleaved pair (x0, x1) 乘 exp(i·a) 恆等於

```
(x0·cos a − x1·sin a,  x0·sin a + x1·cos a)
```

export 適應把這個旋轉寫成實數。代數上相同，不是近似，也不是另一個模型。
要量的是浮點捨入。動到的是兩個函式：
`Llama4TextRotaryEmbedding.forward`（產 `freqs_cis`）與
`apply_rotary_emb`（消費它）。一個實作細節：attention 程式碼對
`position_embeddings` 呼叫 `.to(device)`，所以回傳值必須是 tensor
而不是 (cos, sin) tuple——用 stacked tensor `[bs, seq, head_dim/2, 2]`
裝 (cos, sin)·attention_scaling，介面形狀不變、型別從 complex64
變 float32。

## 過程

環境：本機 x86（AMD EPYC 9D25、4 vCPU 可見、共享 CPU quota、
RAM ~8 GB 且與其他 Phase 6 workstream 共用）、torch 2.15.0+cpu、
transformers 4.57.6、onnx 1.23.2、onnxruntime 1.32.0。條件與
Phase 2 相同：fp32、eager attention、無 KV cache、opset 18、
dummy seq16、batch/seq dynamic。**沒有降 bf16**——fp32 全程跑完，
只是要等 RAM 空出來（見下）。

1. **等負載**：開始時 latency 量測在跑（loadavg ~1.5–2.1、
   MemAvailable ~1.4 GiB），先寫腳本等它結束，避免污染量測也避免
   OOM。之後各階段仍與 accuracy/ET export 等程序共用主機，
   loadavg 1.8–5.2，latency 數字因此標明為受污染的上界。
2. **改寫**：monkeypatch 安裝版 transformers 的 llama4 模組
   （腳本 `export/onnx/export_r1_real_rope.py`；不改 upstream 檔案、
   不改 `models/hf/` 原始檔）：rotary forward 回傳 stacked (cos, sin)；
   `apply_rotary_emb` 用上面的恆等式。`dynamic_rope_update` decorator
   一併拿掉：R1 的 `rope_scaling` 為 null（rope_type="default"），
   上游它只是 no-op 檢查。
3. **等價性證明**（先於 export）：同一組權重、同一 prompt
   （"The capital of France is Paris. The capital of Japan is"，
   13 tokens）、同一 process 內改寫前後各 forward 一次。
   另加隨機 tensor 的 RoPE 單元檢查對 complex 公式。
4. **Export**：dynamo exporter。第一次 118.6 s 成功；發現 wrapper
   未 `eval()` 的 warning 後修正重跑，213.6 s（主機受污染），
   節點數與檔案大小完全相同，報告數字以重跑為準。
5. **ORT 量測**：CPU EP、intra-op threads=4、ORT_ENABLE_ALL、
   warmup 2 + reps 5、同 prompt，與 HF patched reference 比 logits。
   第一次嘗試被 OOM kill（exit 137）：當時另一 workstream 佔
   ~2.4 GB，fp32 權重 3.8 GB 加 torch import 直接爆 RAM。
   做法是讓 ort stage 不 import torch（lazy import）並關
   cpu_mem_arena/mem_pattern，重跑成功。**卡住的是主機 RAM，
   不是圖。**

## 結果

### 數值等價（改寫前 vs 改寫後，fp32）

| 檢查 | 結果 |
|---|---|
| RoPE 單元（隨機 q/k 對 complex 公式） | max\|Δ\| = 4.8e-07 |
| 全模型 logits max\|Δ\|（13 positions） | **1.28e-04** |
| 全模型 logits mean\|Δ\| | 1.5e-05 |
| 最後位置 max\|Δ\| | 4.0e-05 |
| top-1 一致（13 positions） | **13/13**（最後位置同為 token 27286） |

logits 本身 std ≈ 7.4、top-1 margin ≈ 2.7，所以 1e-04 量級的
差異是 22 層傳播後的 fp32 捨入，不影響任何決策。恆等式本身
在單元層級是 5e-07。

### Export 與 ORT

| 項目 | 結果 |
|---|---|
| dynamo export | **成功**（Phase 2 未改寫版失敗） |
| 節點數 | 1864（MatMul 200、Mul 376、Add 200、Gather 91、Cos 1、Sin 1…） |
| 檔案大小 | .onnx 4.1 MB + external data 3.799 GB = **3.803 GB** |
| ORT session load | 28.9 s（受污染主機） |
| ORT forward（13 tokens, 4 threads） | median **0.586 s**、min 0.406 s、5 次全距 0.41–0.81 s |
| ORT vs HF logits max\|Δ\| | 1.56e-04（最後位置 3.2e-05） |
| ORT vs HF top-1 | 13/13 一致；cosine ≈ 1.0（1.000000119，fp32 捨入） |

節點組成有兩個值得記的數字：Pow/ReduceMean/Sqrt/Reciprocal
各 89 個 = RMSNorm/L2Norm 被分解成 primitive op 的痕跡
（22 層 ×（2 RMS + 2 QK-norm）+ final norm = 89，帳對得起來）；
Cos/Sin 各只有 1 個，RoPE 表在圖裡只算一次、22 層共用。

### 成本附註

| 項目 | 成本 |
|---|---|
| 新增程式碼（附註，不是結論） | 31 行非空非註解（區塊含 docstring/空行共 41 行） |
| 檔案 | 1 個腳本 `export/onnx/export_r1_real_rope.py`（monkeypatch；已棄用轉接 `export/onnx/rescue_r1_rope.py`） |
| upstream / 權重檔修改 | **0** |
| 工程時間概念 | 定位+推導+證明約 0.5–1 小時；export wall 2–3.5 分鐘另計。本次實際耗時主要在等共享主機的 latency/accuracy 程序與一次 OOM 重跑，不是改寫本身 |

行數只記在這一列，不是本紀錄的結論。

## 分析

1. **未改寫的 modeling 仍然失敗。** Phase 2 寫的「ONNX 兩種 exporter 都失敗」
   對原本的 complex RoPE 圖仍然成立。這次不是把一個本 repo 送出的 bug
   救援回來，也不是證明那句「ONNX 失敗」是假的。做的是 export 適應：
   同一個旋轉改成實數，圖裡沒有 complex tensor，dynamo 才 lower 得下去。
   legacy exporter 沒重試：dynamo 在這張適應後的圖上已通，
   legacy 的 `unordered_map::at` 這次沒有再追。
2. **這張圖不是 ExecuTorch 8da4w .pte 的部署競爭者。**
   fp32 3.80 GB、無 KV cache：decode 每 token 是一次全長 re-forward，
   跟 ET 8da4w 的 614 MB + KV cache 不是同一個部署物種。
   量化（ORT 動態/靜態量化或 QDQ）與 KV-cache 圖是另外的工作。
   latency 0.41–0.59 s / 13-token forward 也只能當「圖跑得動」的證據：
   主機受污染、無 KV cache、x86——三個條件都在，不能拿去跟 ET decode 比。
3. **partition 覆蓋率在這裡沒意義**：CPU EP 按構造吃下全部
   1864 節點，100% 不是委派成果（同 Phase 0 Qwen3 ONNX 的
   caveat）。真正的圖品質訊號是節點組成：norm 全分解、
   RoPE 只算一次、沒有 complex、沒有 data-dependent shape。
4. **R2 評估（只做分析+小 probe，沒硬跑）**：R2 的
   `rms_norm` 在 dynamo 路徑**已被分解取代**——tiny-module
   probe 證實 weighted `F.rms_norm` → Pow/ReduceMean/Add/Sqrt/
   Reciprocal/Mul×2（7 節點）、scaleless → 6 節點，opset 18
   export 成功；legacy 仍死 `aten::rms_norm` opset 18 不支援
   （與 Phase 4 紀錄一致）。所以 R2 只剩 complex RoPE 一個
   障礙，而且它的 modeling 已內建 `rotary_cos_sin()` 與
   tuple (cos, sin) 的 `apply_rotary_emb` 路徑，剩下的是讓
   `_get_freqs_cis` 的呼叫端改傳 tuple。沒跑的原因是
   RAM：R2 bf16 權重 4.7 GB，本機與其他 workstream 共用時
   放不下（本次 R1 ORT 已 OOM 一次）。
5. **邊界**：等價與 ORT 比對只驗了一個 13-token prompt
   （13 positions）。恆等式是代數的、單元檢查到 5e-07，
   經驗覆蓋就這麼大。perplexity 沒有量（JSON 裡是 null）。
   不要補成 16 題或 perplexity 約 0。

## 重現

```bash
.venv/bin/python export/onnx/export_r1_real_rope.py rope-unit
.venv/bin/python export/onnx/export_r1_real_rope.py equivalence --dtype float32
.venv/bin/python export/onnx/export_r1_real_rope.py export      --dtype float32
.venv/bin/python export/onnx/export_r1_real_rope.py ort         --dtype float32 --threads 4
```

已棄用轉接：`export/onnx/rescue_r1_rope.py`。
權重讀自本機 `models/hf/MobileLLM-R1-950M`（gated，需自行取得
存取）；產物寫入 `models/phase6_onnx/`。fp32 全程峰值 RAM
約 4 GB（ORT stage 已不 import torch）；與其他重程序共用
主機時先看 `/proc/loadavg` 與 MemAvailable。
