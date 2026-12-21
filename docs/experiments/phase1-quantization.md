# Phase 1: 量化對照

> **更正（2026-12-21）。** 以下主張作廢。現行摘要是 README.md 與 docs/ERRATA.md。
> executorch 1.6.0 pip wheel 含 `llama::custom_sdpa` 與 `llama::update_cache`，import `executorch.extension.llm.custom_ops` 與 `executorch.kernels.quantized` 即註冊。舊文「本機 runtime 缺 custom op，所以沒測 latency、跑不了 forward」是誤診；Phase 6 已用該 runtime 跑 Qwen3 `.pte`。
> 本檔 407 MB 的 8da4w 是修 params 前的 artifact：漏了 `rope_theta`（預設 10000，Qwen3 為 1000000）、`use_hf_rope`（預設 false，Qwen3 為 rotate_half／true）、`qk_norm_before_rope`（預設 false，Qwen3 為 true），算錯函數。56.7%、340 子圖、407 MB 仍是圖形狀，不是品質，也不是真正的 Qwen3 latency。
> 修正後參數在 `export/executorch/qwen3_0_6b_params.json`。正確 params 的 8da4w 品質在 Phase 6，不在本階段。舊 bf16 的精度與 latency 在 `results/phase6-qwen3-0_6b-bf16-legacy-artifact.json`（top-1 57.8%、perplexity +290.6% vs HF fp32，16 prompts／296 positions）。
> phase0 JSON conditions 寫 max_seq 2048，Phase 6 寫舊 artifact KV cache 為預設 128。兩份紀錄不一致，本檔不得被引用為 cache 長度。
> 計畫對照是 Qwen3-1.7B；1.7B 的 ET 8da4w 中止，量化對照沒有完成。1.7B 沒有 ET latency 數字，wheel 裡有上述兩個 kernel。本檔沒有 1.7B 的 RoPE 參數紀錄。ONNX dynamic int8 的大小、top-1、forward 維持原紀錄。

日期：2026-12-16/17。環境同 Phase 0。計畫對照是 Qwen3-1.7B，量化矩陣裡做完的主要是 Qwen3-0.6B。
ONNX int8（0.6B 與 1.7B）在 RunPod
（RTX A4000 Secure，US$0.25/hr，31GB RAM）執行，原因：本機 ONNX dynamic
quantization OOM（exit 137，fp32 2.3GB 圖載入 + 量化峰值超過 ~8GB）。
1.7B 的 ET 8da4w 中止，沒有完成量化對照（見 Phase 0）。

## 思考

假設：XNNPACK 的 LLM 加速路徑是量化 kernel（8da4w：INT8 dynamic activation
+ INT4 groupwise weight），量化後 delegate 覆蓋率應大幅上升、
matmul 應被委派；檔案應從 bf16 的 ~1.2GB 降到 ~0.4GB。
ONNX dynamic int8 則是 weight-only 量化，MatMul 變 MatMulInteger，
大小約減半到四分之一，精度損失需量測。

## 過程

- ET：官方 config `qmode: 8da4w, group_size: 128, embedding_quantize: 4,32`，
  dtype_override fp32（官方 qwen3_xnnpack_q8da4w.yaml 的做法）。
  這次 Qwen3-0.6B export 同樣漏了 `rope_theta`、`use_hf_rope`、`qk_norm_before_rope`。
  第一次與 ONNX 量化平行跑時 OOM 被 kill，單獨重跑成功（約 13 分鐘）。
  產出的 407 MB 是修 params 前的 artifact。
  修正後的參數在 `export/executorch/qwen3_0_6b_params.json`，不屬於這次 export。
- ONNX：`quantize_dynamic` QInt8。本機 OOM，移至 RunPod。

## 結果（Qwen3-0.6B）

| 路線 | 覆蓋率 | 子圖 | 檔案 | 備註 |
|---|---|---|---|---|
| ET bf16（Phase 0） | 22.6% | 226 | 1.19 GB | mm 全未委派；修 params 前 |
| ET 8da4w | **2700/4764 = 56.7%** | 340 | **407 MB** | aten_linear 197 全委派；修 params 前 |
| ONNX fp32（Phase 0） | — | — | 2.39 GB | forward 0.337 s |
| ONNX int8 | 見 RunPod 結果 | | | |

ET 8da4w 剩下的非委派大宗：getitem 675、view_copy 280、_assert_scalar 228，
多為 shape/索引簿記 op，不是計算瓶頸。custom_sdpa 28 個留在 portable 路徑，
沒有進 XNNPACK delegate；這個 kernel 在 pip wheel 裡（見文首）。
Activation memory 563 MB（比 bf16 的 311 MB 高，量化/反量化緩衝）。

上表覆蓋率、子圖數、檔案大小是圖形狀。407 MB 這份算的不是 Qwen3，
不能當品質或真正的 Qwen3 latency。正確 params 的 8da4w 品質在 Phase 6。
cache 長度沿用 Phase 0 的衝突紀錄：phase0 JSON conditions 的 max_seq 2048 與 Phase 6 的預設 128 不一致，本檔不引用。

原始數據：`results/phase1-*.json`。
`results/phase1-executorch-qwen3-0_6b-8da4w.json` 的 `latency_note` 已作廢，以文首為準。

## 分析

1. 就切圖而言假設成立：量化不只是壓大小，是**讓加速器吃得下圖的前提**。
   覆蓋率 22.6% → 56.7%，且最重的 linear 全數委派。
   這組數字來自修 params 前的 artifact，不是 Qwen3 的品質或 latency。
2. 子圖數 226 → 340：切得更碎，但每段都是真計算。
   碎片化的 latency 本階段沒有測。pip wheel 含 `llama::custom_sdpa` 與
   `llama::update_cache`，Phase 6 已在該 runtime 執行 Qwen3 `.pte`。
   407 MB 這份是修 params 前的檔，本檔沒有它的 latency，也不能當成真正的 Qwen3 latency。
3. 本階段沒有 ET 量化精度。407 MB 這份算的不是 Qwen3。
   正確 params 的 8da4w 品質在 Phase 6，不在本檔。
   ONNX dynamic int8 的 top-1 與 forward 維持下方原紀錄。

## RunPod 花費

Pod `fon4x360gklcwg`，US$0.25/hr，上限 US$9。實際花費與 terminate
確認見本檔文末更新（跑完即 terminate）。

### ONNX int8 結果（RunPod）

| 模型 | fp32 | int8 dynamic | top-1 | forward（pod CPU） |
|---|---|---|---|---|
| Qwen3-0.6B | 2.39 GB | 601 MB | 15 → 15 一致 | 1.10 s → 1.30 s（變慢） |
| Qwen3-1.7B | 6.89 GB | 1.73 GB | 15 → 25 不一致 | 2.85 s → 2.89 s（持平） |

MatMulInteger 196 個（原 MatMul 253，部分未量化）。
分析：dynamic int8 在這顆 Xeon 上沒有加速（dequant 開銷 + MatMulInteger
kernel 路徑），大小降到四分之一是主要收益；1.7B top-1 改變顯示
weight-only dynamic 量化有可見精度影響，需 perplexity 量測才能定量，
本輪未測。對照 ET 8da4w：407 MB（0.6B，修 params 前的檔）比 ONNX int8 601 MB 更小，
且 linear 全委派給 XNNPACK 量化 kernel。這是大小與切圖的差異。
這份 407 MB 不是 Qwen3 的品質或 latency 證據。

Pod 已 terminate，總花費 US$0.39（餘額 US$9.09 → US$8.70）。
