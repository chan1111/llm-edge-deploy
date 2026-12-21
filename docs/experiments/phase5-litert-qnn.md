> **更正（2026-12-21）**：本檔是 2026-12-17 的實驗紀錄。ExecuTorch XNNPACK 的 latency 與精度已由 Phase 6 在 x86 量測（相對數字、爭用主機，不是手機數字）；`llama::custom_sdpa` 與 `update_cache` 在 executorch 1.6.0 wheel 內。見 `docs/experiments/phase6-latency-accuracy-pareto.md`。QNN 仍是 SM8750 compile_only，沒有 NPU latency。LiteRT-LM 與 llama.cpp 的數字維持原文。後續更正見 `README.md` 與 `docs/ERRATA.md`。

# Phase 5: LiteRT-LM + QNN + llama.cpp — 量化矩陣與 2026 小模型

日期：2026-12-17。設計：`docs/phase5-design.zh-TW.md`。
RunPod 硬上限 US$6；後來擴大模型與量化矩陣，並加了 llama.cpp。
不做 LiteRT NPU AOT。紀錄與 `results/phase5-*.json` 在這個 repo 裡。

## 思考

Phase 0–4 的結論是「量化是加速器覆蓋的前提」（ET XNNPACK bf16 覆蓋率 22.6%、
8da4w 56.7%）。Phase 5 要回答三件事：

1. 同一模型在 LiteRT-LM（graph delegate + dynamic/weight-only 量化）、
   QNN（calibrated PTQ、activation 也量化、NPU context binary）、
   llama.cpp（手寫 kernel、weight-only GGUF）三條路線下，
   體積 / 速度 / 精度各是什麼形狀。
2. INT4 相對 INT8 省多少、掉多少、快多少；block 粒度與 recipe 選擇的影響。
3. 2026 年 <3B 新模型（MiniCPM5-1B/2B、Qwen3.5-0.8B、LFM3-1.7B）
   在各 stack 的支援現況——自製 export 通不通、預轉 artifact 有沒有。

誠實邊界先講：LiteRT 與 llama.cpp 數字是 x86 host CPU（threads=8），
不是手機數字、不外推；QNN 只有 compile_only partition 與 .pte 體積，
無真機 latency；精度是 8 個固定 prompt、greedy 32 tokens、
與 HF bf16 參考的 exact match + word-prefix ratio，
這是嚴苛的字面一致性指標（換個措辭就斷 prefix），不是品質分數；
未跑 wikitext perplexity（時間盒內以固定 prompt 集跨臂一致為準）。

## 過程

### 環境與版本

- LiteRT 臂：litert-lm 0.20.1、litert-torch 0.11.1、ai-edge-litert 2.4.1、
  litert-quantizer 0.12.0、torch 2.14.1、transformers 5.20.2。
  `litert-torch export_hf --cache_length=2048 --prefill_lengths=128,256
  --bundle_litert_lm=true`；benchmark `litert-lm benchmark --backend cpu
  --prefill-tokens 256 --decode-tokens 128 --runs 3 --max-num-tokens 2048
  --cpu-thread-count 8 --cache no`，`/usr/bin/time -v` 量 peak RSS。
  精度：LiteRT Python API 每 prompt 一個 Engine（hybrid state 不污染）、
  ThinkingConfig(enable_thinking=False)、SamplerConfig(top_k=1, temperature=0)。
  腳本 `export/litert/phase5_litert.py`，原始數據 `results/phase5-litert.json`。
- QNN 臂：ExecuTorch 1.6.0 source（commit 4776f71 = v1.6.0 tag）、
  QAIRT SDK 2.51.0.260929、`examples/qualcomm/oss_scripts/llama/llama.py
  --soc_model SM8750 --model_mode hybrid --max_seq_len 2048
  --max_context_len 2048 --prefill_ar_len 128 --compile_only
  --calib_tasks wikitext --calib_limit 1`。腳本 `export/qualcomm/phase5_qnn.sh`、
  `export/qualcomm/register_minicpm5.py`，數據 `results/phase5-qnn.json`，
  partition 用既有 `bench/pte_inspect.py` 拆 .pte。
- llama.cpp 臂：commit b8d32bd（2026-12-17 clone 當日 main），
  自製 GGUF（convert_hf_to_gguf + llama-quantize），
  `llama-bench -p 512 -n 128 -t 8 -r 3`，精度同 8 prompt、
  `llama-cli --temp 0 --chat-template-kwargs '{"enable_thinking":false}'`。
  腳本 `export/llama.cpp/phase5_llama.py`，數據 `results/phase5-llama.json`。
  GGUF 大檔不進 repo，JSON 記大小與 sha256。

### Host 與踩坑（影響數字可比性，必須記錄）

- 主 host（pod2）：RunPod RTX A4000 SECURE US$0.25/hr，Xeon Gold 6133、
  cgroup RAM 31GB。LiteRT 多數 arm 與 llama.cpp 全部在此量測。
- MiniCPM5-1B none、MiniCPM5-2B INT8/INT4 export 在 31GB RAM OOM（rc=137，
  2B export RSS 曾達 27GB），改在 pod3（A40 SECURE US$0.59/hr、
  Xeon Gold 6342、RAM 50GB）export+benchmark，該三臂速度數字 host 不同、
  明顯較快，不可與 pod2 臂直接排名（表中標 †）。
  MiniCPM5-1B weight_only 的 pod2 benchmark 也 OOM，pod3 重 export 後量測（†）。
- 第一台 pod（RTX A2000 community、Xeon E5-2630 v1）CPU 嚴重 throttled 且
  QNN library 執行 SIGILL（ISA 太舊），已 terminate，QNN/llama.cpp 移 pod2 重建。
- QNN recipe 預設 seq_mse_candidates=50 在 host CPU 校準 >1 小時未完，
  改 patch 為 0 後 quantize 約 260 秒；這是與 recipe 預設的偏差，
  精度影響未量測（無真機），partition/體積不受影響的假設未驗證。
- MiniCPM5 QNN 需自註冊 decoder：params JSON 依 HF config、
  convert_weights 用 llama 的 convert_hf_to_meta、quant_recipe 借
  Llama3_1BQuantRecipe、DECODER_MODEL_VERSION 加 llama3 對應。
  註冊成功、quantize+partition 都跑完，但 1B 在 HTP compile 階段
  OOM（rc=137，單獨跑也一樣；Qwen3-0.6B 同流程 peak RSS 26.8GB），
  2B 同樣 OOM 且依砍序不重試。結論：31GB host RAM 不夠 MiniCPM5 QNN compile。
- 磁碟 80GB 多次寫滿（.litertlm + xnnpack cache + decode_qdq.pt2 4–6GB +
  GGUF + HF cache），造成數次 artifact 截斷（GGUF header 全零、.litertlm 0 byte），
  都已重做並以 sha256/大小核對；這是流程教訓，不是模型問題。
- LFM3-1.7B HF 參考需 trust_remote_code=True（custom code），
  在 pod3 補算；其餘模型 HF 參考在 pod2。
- llama.cpp 第一次 benchmark 與 QNN compile 平行跑、數字被污染
  （stddev 巨大），已全部在無平行負載下重跑，JSON 只留乾淨數字。
  第一次 llama-cli 未關 thinking，輸出是 thinking trace，也已重跑。

## 結果

### 5A LiteRT-LM — 自製 export（pod2 host，threads=8；† = pod3 host）

| 模型 | recipe | 體積 | prefill tok/s | decode tok/s | TTFT s | peak RSS | exact | prefix |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | none（fp32） | 2.39GB | 123.0 | 4.67 | 2.31 | 10.3GB | 7/8 | 0.946 |
| Qwen3-0.6B | dynamic_wi8_afp32 | 622MB | 131.1 | 9.63 | 2.09 | 3.33GB | 2/8 | 0.605 |
| Qwen3-0.6B | dynamic_wi4b32_afp32 | 344MB | 90.5 | 9.93 | 2.96 | 2.28GB | 1/8 | 0.512 |
| Qwen3-0.6B | weight_only_wi8_afp32 | 622MB | 151.1 | 6.00 | 1.89 | 16.9GB | 6/8 | 0.795 |
| MiniCPM5-1B | none（fp32）† | 4.33GB | 263.4† | 20.5† | 1.03† | 14.3GB | 1/8 | 0.224 |
| MiniCPM5-1B | dynamic_wi8_afp32 | 1.11GB | 115.2 | 9.78 | 2.34 | 4.60GB | 1/8 | 0.220 |
| MiniCPM5-1B | dynamic_wi4b32_afp32 | 614MB | 36.4 | 9.34 | 7.23 | 2.82GB | 2/8 | 0.267 |
| MiniCPM5-1B | weight_only_wi8_afp32† | 1.11GB | 307.8† | 21.3† | 0.88† | 24.0GB | 1/8 | 0.224 |
| MiniCPM5-2B | dynamic_wi8_afp32† | 2.56GB | 215.8† | 25.4† | 1.23† | 11.5GB | 2/8 | 0.460 |
| MiniCPM5-2B | dynamic_wi4b32_afp32† | 1.43GB | 失敗 | 失敗 | — | — | — | — |

MiniCPM5-2B INT4 artifact 匯出成功（1.43GB）但載入失敗：
XNNPACK delegate 回報 `unsupported scale value (0.000000) in channel 15616
for INT4 tensor`，benchmark 與精度都跑不起來——這是 export 產出的
零 scale 通道問題，記錄為失敗臂，不修工具鏈。

注意 MiniCPM5-1B 連 fp32 none 的 exact/prefix 都只有 1/8、0.224，
與量化版同水準——字面一致性低主要是 template/措辭差異，
不是量化劣化；量化相對 fp32 的增量劣化在這個指標上看不出來。
Qwen3 則清楚分層：fp32 0.946 > weight_only wi8 0.795 > dynamic wi8 0.605
> dynamic wi4b32 0.512。

### 5A LiteRT-LM — 預轉 artifact（非自製，不與自製排名）

| 模型 | 來源 | 量化（依檔名/model card） | 體積 | prefill | decode | TTFT | exact | prefix |
|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | litert-community/Qwen3-0.6B | dynamic INT8 | 614MB | 129.2 | 10.28 | 2.10 | 2/8 | 0.580 |
| Qwen3.5-0.8B | litert-community/Qwen3.5-0.8B | dynamic_wi8_afp32 | 791MB | 144.2 | 19.99 | 1.83 | 3/8 | 0.533 |
| LFM3-1.7B | litert-community/LFM3-1.7B-LiteRT | mixed_int4 ekv2048 | 1.44GB | 79.5 | 14.96 | 3.30 | 2/8 | 0.485 |

官方 Qwen3 INT8 與自製 dynamic_wi8 幾乎同形（614 vs 622MB、
decode 10.28 vs 9.63、prefix 0.580 vs 0.605），自製 export 路徑可信。
Qwen3.5/LFM3 為 hybrid 架構，LiteRT 只能用預轉 artifact（自製 export
不支援），thinking 以 ThinkingConfig 關閉、每 prompt 一個 Engine。

### 5B QNN（SM8750 compile_only，無真機 latency）

| 模型 | scheme | .pte 體積 | partition | export 耗時 / peak RSS |
|---|---|---|---|---|
| Qwen3-0.6B | 預設 16a4w | 692MB | kv_forward 與 prefill_forward 各 1 個 QnnBackend 子圖、0 portable op | 38.5 分 / 26.8GB |
| MiniCPM5-1B | Llama3_1B recipe（借用） | 失敗 | quantize+partition 完成，HTP compile OOM（31GB RAM） | — |
| MiniCPM5-2B | 同上 | 失敗 | OOM，依砍序不重試 | — |
| Qwen3.5-0.8B / LFM3-1.7B | — | 不嘗試 | hybrid 架構無 QNN recipe | — |

QNN 額外 scheme（同 recipe 只改 default_quant_dtype）：
8a8w .pte 541MB，但 partition 碎成 29 子圖——每層一個 `aten::cat`
掉回 portable（28 個），圖被切碎；16a8w .pte 692MB（與 16a4w 同大小）、
維持單一 delegate、0 portable。8a8w 體積反而比 16a4w 小，
推測是 cat 掉回後部分常數不進 context binary（未驗證，不宣稱）。
結論：activation 8-bit 在這個 recipe 下不是免費的，partition 形狀先壞；
16a 是 QNN LLM recipe 的預設甜蜜點（16a4w/16a8w 都整包 delegate）。

Partition 讀法：.pte 裡 kv/prefill 兩張圖各被單一 QnnBackend delegate
整包吃下、delegate 外 0 個 portable kernel call——與 Phase 0 ET XNNPACK
bf16 的 226 子圖碎裂完全不同形。但 delegate 內部 op 覆蓋在 .pte 看不到，
export log 也沒有 delegated/non-delegated 節點表，
所以「100%」只成立於圖層級，不宣稱 op 層級全覆蓋。
.pte 692MB 比 LiteRT INT4（344MB）大一倍、與 INT8（622MB）接近：
16a4w 的權重雖 4-bit，context binary 含兩張圖（kv+prefill）的
編譯產物與常數，這是 NPU AOT 的體積形狀，綁單一 SoC（SM8750）。

### llama.cpp / GGUF（自製，pod2 host，threads=8，pp512/tg128）

| 模型 | 量化 | 體積 | pp512 tok/s | tg128 tok/s | peak RSS | exact | prefix |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | F16 | 1.51GB | 172.9 | 12.43 | 1.62GB | 7/8 | 0.944 |
| Qwen3-0.6B | Q8_0 | 805MB | 198.2 | 18.23 | 0.93GB | 6/8 | 0.913 |
| Qwen3-0.6B | Q4_K_M | 484MB | 312.8 | 36.74 | 0.83GB | 2/8 | 0.482 |
| Qwen3-0.6B | Q4_0 | 469MB | 247.3 | 49.36 | 0.84GB | 2/8 | 0.465 |
| MiniCPM5-1B | F16 | 2.17GB | 127.5 | 11.32 | 2.22GB | 1/8 | 0.222 |
| MiniCPM5-1B | Q8_0 | 1.15GB | 142.8 | 24.71 | 1.23GB | 1/8 | 0.222 |
| MiniCPM5-1B | Q4_K_M | 688MB | 238.2 | 29.88 | 1.10GB | 2/8 | 0.303 |
| MiniCPM5-1B | Q4_0 | 665MB | 187.2 | 30.09 | 1.12GB | 1/8 | 0.179 |
| MiniCPM5-2B | Q8_0 | 2.68GB | 45.8 | 7.81 | 2.75GB | 2/8 | 0.449 |
| MiniCPM5-2B | Q4_K_M | 1.56GB | 85.5 | 10.88 | 2.59GB | 2/8 | 0.391 |

預轉 GGUF（非自製，Q4_K_M）：Qwen3.5-0.8B（unsloth/Qwen3.5-0.8B-GGUF）
533MB、pp512 220.8、tg128 18.60、exact 3/8、prefix 0.531；
LFM3-1.7B（LiquidAI/LFM3-1.7B-GGUF 官方）1.10GB、pp512 107.6、
tg128 17.28、exact 2/8、prefix 0.565。hybrid 架構在 llama.cpp
有預轉 GGUF 可跑，與 LiteRT 預轉 artifact 形成對照：
同模型 Q4_K_M GGUF 比 LiteRT 預轉小（533 vs 791MB、1.10 vs 1.44GB）。

### 跨 stack 對照（Qwen3-0.6B 為主，含 Phase 0/1 既有數字）

| 路線 | 量化（權重/activation/校準） | 體積 | 覆蓋率 | 速度（host CPU） | 精度 prefix |
|---|---|---|---|---|---|
| ET XNNPACK bf16（Phase 0） | bf16 / bf16 / 無 | 1.19GB | 22.6%（226 子圖，matmul 全掉回） | Phase 6 舊 artifact：674.6 ms/token（RoPE 參數錯誤，不代表 Qwen3-bf16 品質；爭用 x86） | 舊 artifact 數值錯誤，見 Phase 6 |
| ET XNNPACK 8da4w（Phase 1） | int4 block / int8 dynamic / 無 | 407MB | 56.7% | Phase 6 修好 params：g32 17.5 ms/token、g128 15.7 ms/token（爭用 x86，另一台 host） | perplexity g32 +5.4%、g128 +48.8%（Phase 6，不是 prefix） |
| ONNX int8（Phase 0/1） | int8 / fp32 / 無 | 601MB | CPU EP 定義使然 | 無加速（fp32 forward 0.337s seq7） | 1.7B top-1 改變 |
| LiteRT dynamic_wi8 | int8 / fp32 dynamic / 無 | 622MB | delegate 內部不可見 | decode 9.63 | 0.605 |
| LiteRT dynamic_wi4b32 | int4 block32 / fp32 dynamic / 無 | 344MB | 同上 | decode 9.93 | 0.512 |
| LiteRT weight_only_wi8 | int8 / fp32 / 無 | 622MB | 同上 | decode 6.00，RSS 16.9GB | 0.795 |
| QNN 16a4w（SM8750） | int4 / int16 / wikitext 校準 PTQ | 692MB .pte | 圖層級單一 delegate、0 portable | 無真機，未測 | 未測（無真機） |
| llama.cpp Q8_0 | int8 / fp / 無 | 805MB | N/A（手寫 kernel） | tg 18.23 | 0.913 |
| llama.cpp Q4_K_M | 混合 4/6-bit / fp / 無 | 484MB | N/A | tg 36.74 | 0.482 |
| llama.cpp Q4_0 | int4 均勻 / fp / 無 | 469MB | N/A | tg 49.36 | 0.465 |

ET XNNPACK 兩列的速度與精度指向 Phase 6，體積與覆蓋率仍是 Phase 0/1 原文。
`llama::custom_sdpa` 與 `update_cache` 在 executorch 1.6.0 wheel 內，Phase 6
因而在 x86 上跑了 Qwen3-0.6B。速度是共享主機上的相對值（prompt 128 / gen 64），
條件與本 phase 的 pod2、threads=8 不同，也不是手機數字，兩套數字分開讀。
精度是 16 題 teacher-forcing 的 perplexity，不是本表其他列的 8-prompt prefix。
8da4w 列是修好 RoPE 參數之後的量測：g32 decode 17.5 ms/token、perplexity +5.4%；
g128 decode 15.7 ms/token、perplexity +48.8%。該列 407MB 仍是 Phase 1 的體積。
bf16 的 674.6 ms/token 來自 RoPE 參數錯誤的舊 artifact，不代表 Qwen3-bf16 品質。
QNN 列維持 SM8750 compile_only，沒有 NPU latency。完整表見
`docs/experiments/phase6-latency-accuracy-pareto.md`。

校準型（QNN PTQ，activation 也量化）與 weight-only/dynamic 型
不可直接排名精度：前者的精度取決於校準資料與 activation 量化誤差，
且本 phase 無真機可量；後者 activation 保持 fp，誤差只來自權重。
Activation 量化與否是關鍵差異軸，也是 QNN 能上 NPU 的前提。

## 分析

1. **INT4 vs INT8（LiteRT）**：Qwen3 體積 622→344MB（-45%），
   decode 9.63→9.93（幾乎不變），prefill 131→91（-31%），
   prefix 0.605→0.512。MiniCPM5-1B 體積 1.11GB→614MB（-45%），
   decode 9.78→9.34，prefill 115→36（-69%，TTFT 2.34→7.23s）。
   結論：dynamic INT4 在 x86 host 上省體積、不省時間，prefill 還明顯變慢
   （dequant 成本）；它的價值在手機儲存/記憶體頻寬，不在 host 速度。
2. **Recipe 甜蜜點**：LiteRT 預設 dynamic_wi8 是合理甜蜜點（體積/速度平衡）；
   weight_only_wi8 精度最好（0.795）但 decode 最慢、RSS 爆炸（16.9GB，
   權重在 runtime 展開），不適合 edge。llama.cpp 的甜蜜點是 Q8_0
   （prefix 0.913 接近 F16 的 0.944，decode 還比 F16 快 47%）；
   Q4_K_M/Q4_0 速度再翻倍但 prefix 掉到 0.48 水準。
3. **K-quant vs 均勻 4-bit**：Q4_K_M（重要權重 6-bit）比 Q4_0 大 3%、
   prefix 略好（0.482 vs 0.465，MiniCPM 0.303 vs 0.179），
   但 decode 慢 26%（36.7 vs 49.4）——Q4_0 的均勻格式在 x86 上
   kernel 路徑更直接；Arm repack 的優勢要在 Arm 上才看得到，本 phase 未測。
4. **手寫 kernel vs delegate**：同模型同位寬（Qwen3 INT8）llama.cpp
   decode 18.2 vs LiteRT 9.63，約 1.9 倍；INT4 檔 llama.cpp 36.7–49.4
   vs LiteRT 9.93，約 4–5 倍。體積 llama.cpp 較大（Q8_0 805 vs 622MB，
   含 tokenizer/embedding 全精度等差異）。Delegate 路線的價值不在
   x86 CPU 速度，而在同一 artifact 能切到 GPU/NPU delegate；
   手寫 kernel 路線在 CPU 上就是快，但每種硬體要自己的 kernel。
   Coverage 欄對 llama.cpp 寫 N/A 是因為它沒有 graph partition 概念。
5. **量化與覆蓋率**：延續 Phase 1——ET bf16 matmul 全掉回（22.6%）、
   8da4w 升到 56.7%；QNN 16a4w 圖層級整包 delegate；
   LiteRT dynamic 量化是預設路徑、fp32 none 反而 decode 最慢。
   三條路線一致：加速器快路徑都是量化 kernel，量化是覆蓋前提，
   不是事後壓縮。ET XNNPACK 的 x86 latency 與精度見 Phase 6，
   上表已改指向該紀錄，本段只談覆蓋率。
6. **2026 小模型支援現況**：MiniCPM5（標準 Llama 架構）LiteRT 自製
   export 通（2B INT4 artifact 有零 scale bug）、llama.cpp 自製 GGUF 通、
   QNN 註冊通但 compile RAM 爆。Qwen3.5/LFM3（hybrid）LiteRT 只能預轉、
   QNN 無 recipe；架構越新，stack 支援越靠官方/社群預轉 artifact，
   自製路線的自由度在標準架構上才成立。
7. **未量測**：QNN 真機 latency/精度、LiteRT/llama.cpp 手機（Arm）數字、
   wikitext perplexity、QNN seq_mse=50 與 0 的精度差、
   MiniCPM5-2B INT4 修復。以上都不外推、不估計。
   ET XNNPACK 的 Qwen3-0.6B latency 與精度已由 Phase 6 量測（executorch
   1.6.0 wheel 含 `llama::custom_sdpa` 與 `update_cache`），見上表與
   `docs/experiments/phase6-latency-accuracy-pareto.md`。QNN 仍是
   SM8750 compile_only，沒有 NPU latency。

## 花費與收尾

RunPod 自開 pod 全部已 terminate（pod1 A2000、pod2 A4000、pod3 A40
與數台短命嘗試 pod；帳戶上其他任務的 pod 未碰）。
花費以 pod 費率×時數估算（期間餘額有外部 top-up，餘額差不可用）：
pod1 約 1.85h×US$0.12、pod2 約 6.9h×US$0.25、pod3 約 0.9h×US$0.59
加短命嘗試，合計約 US$2.7，低於 US$6 硬上限（估算，非帳單實測）。
原始數據：`results/phase5-litert.json`、`results/phase5-qnn.json`、
`results/phase5-llama.json`。權重/.litertlm/.pte/GGUF/QAIRT SDK
均不在 repo 追蹤範圍，JSON 記大小與 sha256（GGUF/QNN）。
