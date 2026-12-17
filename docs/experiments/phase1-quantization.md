# Phase 1: 量化對照

日期：2026-12-16/17。環境同 Phase 0；ONNX int8 與 1.7B 部分在 RunPod
（RTX A4000 Secure，US$0.25/hr，31GB RAM）執行，原因：本機 ONNX dynamic
quantization OOM（exit 137，fp32 2.3GB 圖載入 + 量化峰值超過 ~8GB）。

## 思考

假設：XNNPACK 的 LLM 加速路徑是量化 kernel（8da4w：INT8 dynamic activation
+ INT4 groupwise weight），量化後 delegate 覆蓋率應大幅上升、
matmul 應被委派；檔案應從 bf16 的 ~1.2GB 降到 ~0.4GB。
ONNX dynamic int8 則是 weight-only 量化，MatMul 變 MatMulInteger，
大小約減半到四分之一，精度損失需量測。

## 過程

- ET：官方 config `qmode: 8da4w, group_size: 128, embedding_quantize: 4,32`，
  dtype_override fp32（官方 qwen3_xnnpack_q8da4w.yaml 的做法）。
  第一次與 ONNX 量化平行跑時 OOM 被 kill，單獨重跑成功（約 13 分鐘）。
- ONNX：`quantize_dynamic` QInt8。本機 OOM，移至 RunPod。

## 結果（Qwen3-0.6B）

| 路線 | 覆蓋率 | 子圖 | 檔案 | 備註 |
|---|---|---|---|---|
| ET bf16（Phase 0） | 22.6% | 226 | 1.19 GB | mm 全未委派 |
| ET 8da4w | **2700/4764 = 56.7%** | 340 | **407 MB** | aten_linear 197 全委派 |
| ONNX fp32（Phase 0） | — | — | 2.39 GB | forward 0.337 s |
| ONNX int8 | 見 RunPod 結果 | | | |

ET 8da4w 剩下的非委派大宗：getitem 675、view_copy 280、_assert_scalar 228，
多為 shape/索引簿記 op，不是計算瓶頸；custom_sdpa 28 個仍在 portable 路徑。
Activation memory 563 MB（比 bf16 的 311 MB 高，量化/反量化緩衝）。

原始數據：`results/phase1-*.json`。

## 分析

1. 假設成立：量化不只是壓大小，是**讓加速器吃得下圖的前提**。
   覆蓋率 22.6% → 56.7%，且最重的 linear 全數委派。
2. 子圖數 226 → 340：切得更碎，但每段都是真計算；
   碎片化成本要等真機 latency 才能評，本機 ET runtime 缺 custom op 未測。
3. 精度：ET 路線本機無法跑 forward，量化精度損失未測，誠實標示。
   ONNX int8 的 top-1 一致性在 RunPod 結果中。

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
本輪未測。對照 ET 8da4w：407 MB（0.6B）比 ONNX int8 601 MB 更小，
且 linear 全委派給 XNNPACK 量化 kernel——量化方案與 backend 的綁定
正是兩條路線的核心差異。

Pod 已 terminate，總花費 US$0.39（餘額 US$9.09 → US$8.70）。
