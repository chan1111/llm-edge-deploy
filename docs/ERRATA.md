# 勘誤

能引用的結論在 [FINDINGS.zh-TW.md](FINDINGS.zh-TW.md)，英文表在 [README](../README.md)。這份文件只記以前被寫成發現、現在不能引用的事。`docs/experiments/` 是實驗日誌。`docs/UPGRADE_PLAN.md` 與 `docs/DESIGN.zh-TW.md` 是計畫，不是結果。

## E1. Qwen3-0.6B 的 RoPE 參數是這個 repo 設錯的

Phase 0/1 的 ExecuTorch 參數漏了三個欄位，於是吃進 llama transformer 的預設值：

| 欄位 | 當時的 artifact | Qwen3 應有的值 |
|---|---|---|
| `rope_theta` | 10000 | 1,000,000 |
| `use_hf_rope` | false（interleaved pair） | true（rotate_half） |
| `qk_norm_before_rope` | false | true |

這是 export 設定錯誤。圖還是那張圖，所以 delegate 覆蓋率還能用；模型算的不是 Qwen3。

已核對的後果記在 `results/phase6-qwen3-0_6b-bf16-legacy-artifact.json`（同一份 bf16 檔，1,193,264,208 bytes）：16 題、296 個 teacher-forcing positions，對 HF fp32 的 top-1 是 57.8%，perplexity +290.6%。那份 latency（decode 674.6 ms/token）是錯函數的速度，不是 Qwen3-bf16 的速度。用它對上修正後 8da4w 的約 16 ms/token，得到的「約 40 倍」同樣不能代表 Qwen3-bf16。只改 `rope_theta` 與 QK-norm 順序的中間結果（筆記裡的 top-1 38.9%）沒有寫進 `results/`。

Phase 1 的 8da4w 檔是 406,577,792 bytes，同樣來自修正前的參數。不要把它的覆蓋率以外的數字當成 Qwen3 品質。修正後重匯的 Pareto 在 `results/phase6-qwen3-0_6b-8da4w_g*.json`（g128 是 407,559,168 bytes，和 Phase 1 不是同一個檔）。正確參數在 `export/executorch/qwen3_0_6b_params.json`。

Phase 0 JSON 的 `conditions` 寫 `max_seq 2048`。Phase 6 的紀錄說這份舊 artifact 的 KV cache 是預設 128。兩筆對不上。不要從這份 repo 引用那個 cache 長度。

Qwen3-1.7B 沒有留下「用了哪份 params」的紀錄，不要把 E1 外推到 1.7B。

## E2. 「pip runtime 沒有 custom_sdpa」是誤判

Phase 0–4 的 JSON 與日誌寫過：本機 ExecuTorch wheel 缺 `llama::custom_sdpa` / `llama::update_cache`，所以不能跑 `.pte`。這個原因是錯的。executorch 1.6.0 的 wheel 裡就有這兩個 kernel，import 後會註冊：

```python
from executorch.extension.llm.custom_ops import custom_ops
from executorch.kernels import quantized
```

Phase 6 就是用這個 runtime 跑了 Qwen3 與 MobileLLM-R1 的 `.pte`。當時沒量到 latency，是因為這一步沒做，不是因為 kernel 不存在。

MobileMoE 官方 `.pte` 是另一件事。它要的 torchao kernel（`_shared_embedding_4bit`、`_linear_8bit_act_4bit_weight`）不在 x86 pip runtime 裡，官方檔的目標是 arm64。那個「這台機器跑不了」仍然成立。

## E3. ONNX 沒有被 rescue

未改寫的 MobileLLM-R1 / R2，兩種 ONNX exporter 都失敗。R1/R2 的直接原因是 complex RoPE（`freqs_cis`）沒有 ONNX decomposition；R2 的 legacy exporter 另外還不吃 opset 18 的 `aten::rms_norm`（dynamo 路徑會把它拆掉）。MobileMoE 失敗是因為 data-dependent routing（`if not mask.any()`）進不了靜態圖。這些失敗紀錄仍然有效：`results/phase2-onnx-mobilellm-r1-950m.json`、`results/phase4-onnx-mobilellm-r2-2p5b.json`、`results/phase3-onnx-mobilemoe-s-sft.json`。

後來對 R1 做的事是 export 適配：把複數旋轉改成實數 cos/sin，代數上是同一個旋轉。腳本是 `export/onnx/export_r1_real_rope.py`。`export/onnx/rescue_r1_rope.py` 只是舊檔名的轉呼叫。不要把這件事寫成 rescue，也不要把「改了幾行」寫成結論。

適配之後的圖（`results/phase6-onnx-rescue-r1.json`，檔名沿用舊稱）：

- fp32、無 KV cache、3,802,839,810 bytes、1864 nodes
- 與未改寫 HF fp32 比，同一個 13-token prompt：logits max|Δ| 1.28e-04，top-1 13/13
- ORT 對改寫後的 HF：max|Δ| 1.56e-04，top-1 13/13
- perplexity 是 null。沒有 16 題那組的分數

所以「R1 的 ONNX fp32 在同一套 prompt 上 top-1 100%、perplexity 約 0」不成立。13-token 的一致只說明這次改寫沒有把旋轉改壞，不能拿來替量化 artifact 的 perplexity 背書。這張圖也不是可以拿去跟 614 MB 的 8da4w `.pte` 比部署的東西。

## E4. context 256→512 的 decode 跳升已被否證

Phase 6 看到 Qwen3 8da4w g128 的 wall-clock decode 在 context 256 與 512 之間跳了約 4 倍，並懷疑 `custom_sdpa` / `update_cache` 有尺寸門檻。Phase 7（`results/phase7-decode-context.json`，`docs/experiments/phase7-decode-context.md`）的 CPU 時間對 context 是線性的：斜率 0.104 ms/context-token，R²=0.989，沒有折點。`update_cache` 不是主因。wall-clock 中位數的翻轉來自這台共享機器的雙峰負載。不要再引用那個跳升。

## 讀日誌時還會踩到的寫法

- 設計稿的對照組是 Qwen3-1.7B。實際跑完的對照組是 Qwen3-0.6B。1.7B 只有 bf16 partition（覆蓋率 22.59%，3,442,314,704 bytes）和 ONNX fp32/int8；8da4w 匯出中止，沒有數字。
- `docs/UPGRADE_PLAN.md` 開頭的「完全沒有 latency / accuracy」是寫計畫時的缺口，不是現況。Phase 6 量過指定設定的 x86 latency 與 accuracy。
- `bench/reproduce.py` 一度寫成 Qwen3 / R1 沒有進 repo 的 export config。`export/executorch/qwen3_0_6b_xnnpack_8da4w.yaml` 與 `export/executorch/mobilellm_r1_xnnpack_8da4w.yaml` 都在。`make reproduce` 仍然只會跑 Qwen3-0.6B 的 ONNX export，不會產出 schema-v1 JSON。
- MobileLLM-R1 在 Hugging Face 裡走 Llama 4 text stack（complex RoPE、RoPE 之後的 scaleless QK-norm）。這是載入路徑，不是「有人在 vLLM 做過原生支援」的實驗結果。

可以引用的測量在 [FINDINGS.zh-TW.md](FINDINGS.zh-TW.md)。

## 還沒做

- 任何手機或 NPU 的 latency
- Qwen3-1.7B 8da4w
- 修正參數後的 Qwen3 bf16 重匯（本機 RAM 不夠的那次沒有完成）
- R2 forward 補上被丟掉的兩個 op 之後的重匯
- R1 混合精度的端到端 artifact
- R1 ONNX 圖的量化、KV cache，以及 16 題 perplexity
- R2 / MobileMoE 的 real-valued 或靜態 routing ONNX 適配（沒跑完）
- `make reproduce` 產出 schema-v1 JSON
