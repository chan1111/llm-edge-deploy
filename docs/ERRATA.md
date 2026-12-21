# 勘誤

這份文件是現況。`README.md` 只摘要仍然成立的測量。`docs/experiments/` 是當時的實驗日誌；文首的「更正」框若與本文衝突，以本文為準。`docs/UPGRADE_PLAN.md` 與 `docs/DESIGN.zh-TW.md` 是計畫與設計，不是結果。

下面四件事以前被寫成發現或 rescue。它們不是。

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

## 仍然成立、可以引用的測量

數字以 `results/*.json` 為準。x86 latency 都是共享主機上的相對值，不是手機，也不是 NPU。

**Delegate 覆蓋率（節點數，XNNPACK）。** bf16 的 matmul 沒被委派；8da4w 之後 linear 被委派，覆蓋率大約加倍。Qwen3 這兩列是 E1 那批 artifact 的圖形狀，只代表 partition：

| 模型 | bf16 | 8da4w | 8da4w 檔案 |
|---|---|---|---|
| Qwen3-0.6B | 1012/4480 = 22.59% | 2700/4764 = 56.68% | 406,577,792 bytes（E1，品質無效） |
| MobileLLM-R1-950M | 796/3482 = 22.86% | 2080/3706 = 56.13% | 614,132,096 bytes |
| MobileLLM-R2-2.5B | 2340/7708 = 30.36% | 4588/7360 = 62.34%（516 subgraphs） | 1,547,667,968 bytes（見下，函數是錯的） |

FLOPs 加權覆蓋率不是量到的。`bench/make_charts.py` 假設 8da4w 的 linear 都委派、剩下的計算是 `custom_sdpa`，decode、batch=1。context 1024 時 R1 93.2%、R2 94.9%；context 2048 時 87.3%、90.3%。

**Qwen3-0.6B，修正參數後的 8da4w**（16 題、296 positions、HF fp32；x86，prompt 128 / gen 64）：

| group | bytes | top-1 | perplexity Δ | decode |
|---|---|---|---|---|
| 32 | 435,495,936 | 75.0% | +5.4% | 17.5 ms/token |
| 64 | 416,871,424 | 75.0% | +20.4% | 16.2 ms/token |
| 128 | 407,559,168 | 70.6% | +48.8% | 15.7 ms/token |
| 256 | 402,903,040 | 62.2% | +48.7% | 16.6 ms/token |

**MobileLLM-R1 8da4w**（16 題、355 positions，不是 296）：g32 perplexity +92.6%、top-1 52.7%、decode 19.8 ms/token（658,645,376 bytes）；g128 perplexity +296.7%、top-1 38.0%、decode 18.1 ms/token。同一份 group size 不能從 Qwen3 抄過來。

**R1 量化損失的模擬**（`results/phase7-r1-quant-loss.json`，fake-quant，不是重新 export）：weight-only g32 模擬 +77.9%，約是實測 +92.6% 的八成。只量化 `down_proj` 是 +40.9%；整個 MLP +45.7%；tied embedding +5.2%。混合精度沒有做成 artifact，也沒有重跑 ExecuTorch。

**R2 的 `.pte` 不是 R2。** ExecuTorch 1.6 的 llama `Transformer.forward` 丟掉 embedding norm 與 logit soft cap。HF bf16 ablation（`results/phase6-mobilellm-r2-ablation.json`）：拿掉 soft cap，top-1 仍是 100%，perplexity 149.5 → 446.5；拿掉 embedding norm，top-1 對完整模型只剩 6.4%。覆蓋率可以留，latency / accuracy 不能拿這份 `.pte` 代表 R2。

**MobileMoE-S** 官方 INT4 QAT `.pte` 被重現到 byte-identical，953,349,776 bytes。重的計算在 torchao / llama custom kernel，不在 XNNPACK delegate 裡。

**Qwen3 ONNX fp32**（`results/phase6-qwen3-0_6b-onnx-fp32-accuracy.json`）在 296 positions 上 top-1 100%、perplexity Δ 約 0。這是 Qwen3，不是 R1。

Phase 5 的 LiteRT-LM、llama.cpp、QNN 數字留在 `docs/experiments/phase5-litert-qnn.md` 與 `results/phase5-*.json`。llama.cpp / LiteRT 是 x86 host CPU。QNN 是 SM8750 `compile_only`，沒有 NPU latency。

## 還沒做

- 任何手機或 NPU 的 latency
- Qwen3-1.7B 8da4w
- 修正參數後的 Qwen3 bf16 重匯（本機 RAM 不夠的那次沒有完成）
- R2 forward 補上被丟掉的兩個 op 之後的重匯
- R1 混合精度的端到端 artifact
- R1 ONNX 圖的量化、KV cache，以及 16 題 perplexity
- R2 / MobileMoE 的 real-valued 或靜態 routing ONNX 適配（沒跑完）
- `make reproduce` 產出 schema-v1 JSON
