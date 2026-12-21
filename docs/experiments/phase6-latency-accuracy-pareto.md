# Phase 6: latency / accuracy / 量化 Pareto（升級計畫 B+A+C）

> **更正（2026-12-21）**：Phase 0/1 的 Qwen3 參數不完整是本 repo 的 export 設定勘誤，不是研究發現。「decode 成本隨 context 跳升」已於 2026-12-18 否證。以 `README.md` 與 `docs/ERRATA.md` 為準。

日期：2026-12-17。狀態：Qwen3-0.6B 完成；R1 見文末；R2 ablation 完成。
環境：本機 x86（4 vCPU 可見、共享 CPU quota 約 1.5 cores、RAM ~8GB）、
executorch 1.6.0、torch 2.15.0+cpu、transformers 4.57.6、onnxruntime 1.32.0。
量測條件：warmup 2 + 5 reps median、prompt 128 / gen 64（另註明者除外）；
主機與其他 Phase 6 工作共用（loadavg 0.5–3.4），絕對 latency 是受污染的
相對數字，不是手機數字。Accuracy：`bench/prompts.jsonl` 16 題（EN/zh-TW）、
reference = HF fp32。Qwen3 是 296 個 teacher-forcing positions；R1 是
355。不要把 296 套到 R1。

一句話結論：**修正參數後的 8da4w，group size 從 128 改到 32，perplexity 損失從 +49% 降到 +5%。**
舊 bf16 artifact 的 674.6 ms/token 是設錯 RoPE 的函數。用它除上 8da4w 的約 16 ms/token 得到的「40 倍」不能代表 Qwen3-bf16。
Phase 0/1 的參數不完整是本 repo 的 export 設定勘誤，見下一節。

## 勘誤：Phase 0/1 Qwen3 export 參數不完整

這是本 repo 的 export 設定錯誤。是勘誤，不是研究發現，也不是面試故事。
舊 params JSON 缺三個欄位，全部吃 ExecuTorch llama transformer 預設值。
量測是為了讓這些 artifact 不會被引用成 Qwen3 的品質。

| 欄位 | 舊 artifact（ExecuTorch 預設） | Qwen3 正確值 |
|---|---|---|
| rope_theta | 10000 | 1,000,000 |
| use_hf_rope | false（interleaved pair） | true（rotate_half / NeoX） |
| qk_norm_before_rope | false | true |

證據鏈：舊 bf16 artifact top-1 agreement 57.8%、ppl +290.6%
（`results/phase6-qwen3-0_6b-bf16-legacy-artifact.json`）；
ONNX fp32 對照組 top-1 100%（同一 296 positions）。只補 rope_theta 與
qk_norm 順序的那次，筆記寫過 top-1 38.9%，但沒有寫進 `results/`，不要當存檔數字引用。
再補 `use_hf_rope` 之後的 g128 在
`results/phase6-qwen3-0_6b-8da4w_g128.json`：top-1 70.6%、ppl +48.8%。
覆蓋率是圖形狀，不受這三個欄位影響。
舊 artifact 的 latency 是錯函數的速度，不是 Qwen3-bf16 的速度。
補完的 params 在 `export/executorch/qwen3_0_6b_params.json`，
8da4w YAML 在 `export/executorch/qwen3_0_6b_xnnpack_8da4w.yaml`。
`make reproduce` 仍然不會呼叫 `export_llm`。
Phase 6 當時把舊 artifact 的 KV cache 記成預設 128；Phase 0 JSON 的
`conditions` 寫 max_seq 2048。兩筆衝突，不要引用那個 cache 長度。

## 發現 2：latency（Qwen3-0.6B，x86 相對數字）

| Config | TTFT p128 | decode | tok/s | 檔案 | RSS peak |
|---|---|---|---|---|---|
| bf16（舊 artifact） | 68.3 s | 674.6 ms/tok | 1.5 | 1.19 GB | 1.90 GB |
| 8da4w g32 | 540 ms | 17.5 ms/tok | 57 | 435 MB | — |
| 8da4w g64 | 474 ms | 16.2 ms/tok | 62 | 417 MB | — |
| 8da4w g128 | 489 ms | 15.7 ms/tok | 63.8 | 408 MB | 1.32 GB |
| 8da4w g256 | 493 ms | 16.6 ms/tok | 60 | 403 MB | — |

表上的 bf16 列是設錯 RoPE 的舊 artifact：matmul 沒被委派，decode 674.6 ms/token。
修正參數後的 bf16 沒有重匯成功（本機 OOM），所以沒有 Qwen3-bf16 對 8da4w 的速度倍數。
同一函數上比得了的是下面各 group 的 8da4w。bf16 圖上 matmul 沒被委派，這件事仍在 Phase 0 的覆蓋率裡。
Thread sweep（OMP_NUM_THREADS 1/2/4）：decode 20.1/19.6/19.2 ms，
幾乎不 scaling——共享 CPU quota 約 1.5 cores 且 env 可能沒傳到
XNNPACK threadpool，這組數字只能說「在此主機上量不到 scaling」，
不能推論 XNNPACK 本身。MobileMoE 官方 .pte 本機跑不起來：
torchao custom kernels（`_shared_embedding_4bit`、
`_linear_8bit_act_4bit_weight`）不在 pip runtime 裡，142 個
instruction 無 kernel——官方 .pte 是 arm64 目標，x86 pip runtime
不是它的執行環境，latency 未測且原因明確。

## 發現 3：量化 Pareto（Qwen3-0.6B，修好 params 後）

| Config | 檔案 | top-1 agreement | ppl Δ | decode |
|---|---|---|---|---|
| ONNX fp32（對照） | 2.39 GB | 100% | ~0% | 無 KV cache |
| 8da4w g32 | 435 MB | 75.0% | **+5.4%** | 17.5 ms/tok |
| 8da4w g64 | 417 MB | 75.0% | +20.4% | 16.2 ms/tok |
| 8da4w g128 | 408 MB | 70.6% | +48.8% | 見 results |
| 8da4w g256 | 403 MB | 62.2% | +48.7% | 16.6 ms/tok |

結論句：**g32 比 g128 多 27 MB（+6.6%），換 ppl 損失從 +49% 降到
+5%，decode 只慢約 8%。** 官方 qwen3 config 用 g32 不是隨便選的；
Phase 1 用的 g128（抄 Mobile 設定）對 0.6B 太粗。int8 qmode export
在 ET 1.6 直接 crash（ConvertToLinearPass shape bug），bf16 重新
export 本機 OOM（fp32 graph + 8GB RAM），兩者都記錄未完成。
Accuracy 樣本小（296 positions），百分比是相對排序證據，不是
benchmark 分數；top-1 agreement 對小模型量化本來就敏感，ppl Δ
是較穩定的指標。

## 發現 4：R2 缺口量化（ablation，HF bf16 reference）

ET 1.6 export 靜默丟掉 R2 的 embedding norm 與 logit soft cap。
把 reference 三種拆法量測（同 prompt set）：

| 拆掉 | top-1 vs full | ppl |
|---|---|---|
| soft cap（temp 20） | 100% | 149.5 → 446.5 |
| embedding norm | **6.4%** | 149.5 → 838,376 |
| 兩者（= .pte 實際計算） | **6.4%** | 149.5 → 6,073,382 |

結論句：**R2 的 .pte 不是「數值不 bit-faithful」，是算的根本是
另一個函數**——embedding norm 是承重牆，拿掉模型就垮；soft cap
只影響 logit 尺度（top-1 不變、ppl 變差）。Phase 4 的 coverage
數字仍然成立（圖形狀），但那個 artifact 不能部署、不能拿來量
accuracy/latency 代表 R2。修法是 patch ET llama transformer
forward 補上兩個 elementwise op（partition 成本約 2 nodes），
或等上游；full-model ppl 149.5 絕對值偏高（prompt set/模型特性），
相對 ablation 才是主張。腳本：`bench/r2_ablation.py`。

## 已否證：decode 成本隨 context 跳升

> **已否證（2026-12-18）**：本節不是待查問題。見 `docs/experiments/phase7-decode-context.md`。

當時的 wall-clock（Qwen3 8da4w g128）：prompt 128 → 15.7 ms/token、
256 → 20.8、512 → 82.0。256 到 512 之間跳 4 倍。
TTFT 則正常 scaling（489/1204/2990 ms）。

這些數字保留。當時把它讀成 custom_sdpa / update_cache 在某個
cache 尺寸後走慢路徑，這個讀法不成立。Phase 7：CPU 時間隨 context
線性成長（斜率 0.104 ms per context token，R²=0.989）。wall-clock
median 的翻轉是雙峰的主機負載，不是 kernel 門檻。主導的是
custom_sdpa 讀 fp32 KV cache；update_cache 不是。

## R1（ET 本機重新 export + latency/accuracy）

g128 artifact 檔案大小與 Phase 2 pod export 逐 byte 相同
（614,132,096 B），本機重現成立。Coverage 2080/3706 = 56.13%、
268 subgraphs，與 Phase 2 一致。

| Config | 檔案 | TTFT p128 | decode | top-1 | ppl Δ |
|---|---|---|---|---|---|
| 8da4w g128 | 614 MB | 619 ms | 18.1 ms/tok（55.3 tok/s） | 38.0% | +296.7% |
| 8da4w g32 | 659 MB | 725 ms | 19.8 ms/tok（50.4 tok/s） | 52.7% | +92.6% |
| real-valued RoPE 的 fp32 ONNX 圖 | 3.80 GB | 586 ms（13 tok） | 無 KV cache | 13/13（這一個 prompt） | 未測 |

欄位註：最後一列是 export 適應後的 fp32 圖，沒有 KV cache，
不與同表的 ExecuTorch 8da4w .pte 比部署。586 ms 是 13-token forward。
top-1 13/13 與 perplexity「未測」來自 `results/phase6-onnx-rescue-r1.json`
（`perplexity` 是 null）。不要把它寫成 16 題上的 100% 或 perplexity 約 0。
紀錄在 `docs/experiments/phase6-onnx-real-rope.md`。

結論句：**同樣的 8da4w，R1 的量化損失比 Qwen3 大一個量級**
（g32 仍 +93% ppl vs Qwen3 +5%）。group size 的方向可以留，幅度不能
從 Qwen3 抄。這張 ONNX 圖只在一個 13-token prompt 上對過改寫前後的
HF，不能拿來證明量化損失在 artifact 側。
Phase 7 的 fake-quant 模擬後來把主因指到 MLP `down_proj`，不是
embedding；那仍是模擬，沒有新的 `.pte`。Reference ppl 154.8 絕對值
偏高，相對 Δ 才是主張。R1 這張表是 355 positions，不是上面 Qwen3 的 296。

## 未完成與原因

- R2 artifact latency/accuracy：artifact 數值錯誤（發現 4），量了也沒意義；
  本機重新 export 2.5B 有 OOM 風險，未跑。
- MobileMoE latency：torchao kernels 不在 x86 pip runtime（發現 2）。
- bf16 修好版 export：本機 OOM；int8 qmode：ET 1.6 crash。
- 真機（arm64/NPU）數字：無硬體，harness 已寫成換機重跑即可。
- 花費：本 workstream 全部本機，US$0（預算上限 US$10 未動用；
  Mobile 權重已在本機，RunPod 下載 gated 權重需要 token，不走那條路）。
