# Phase 0: Qwen3 對照組 — ExecuTorch vs ONNX

> **更正（2026-12-21）。** 以下主張作廢。現行摘要是 README.md 與 docs/ERRATA.md。
> executorch 1.6.0 pip wheel 含 `llama::custom_sdpa` 與 `llama::update_cache`，import `executorch.extension.llm.custom_ops` 與 `executorch.kernels.quantized` 即註冊。舊文把 ET latency 未測歸因於缺這兩個 kernel，是誤診；Phase 6 已用該 runtime 跑 Qwen3 `.pte`。
> Qwen3-0.6B export 漏了 `rope_theta`（ET 預設 10000，Qwen3 為 1000000）、`use_hf_rope`（預設 false，Qwen3 為 rotate_half／true）、`qk_norm_before_rope`（預設 false，Qwen3 為 true）。那些 artifact 算錯函數。覆蓋率、子圖數、檔案大小仍是圖形狀量測，不是品質，也不是真正的 Qwen3 latency。
> 修正後參數在 `export/executorch/qwen3_0_6b_params.json`。舊 bf16 的精度與 latency 在 `results/phase6-qwen3-0_6b-bf16-legacy-artifact.json`（top-1 57.8%、perplexity +290.6% vs HF fp32，16 prompts／296 positions）。
> phase0 JSON conditions 寫 max_seq 2048；Phase 6 寫舊 artifact 的 KV cache 是預設 128。兩份紀錄不一致，本檔不得被引用為 cache 長度。
> 計畫對照是 Qwen3-1.7B，做完的主要是 0.6B。1.7B 量到 bf16 ET partition，8da4w 中止，對照矩陣沒有完成。本檔沒有 1.7B 的 RoPE 參數紀錄。1.7B 沒有 ET latency 數字；wheel 裡有上述兩個 kernel。

日期：2026-12-16/17。環境：本機 Linux、Python 3.12、4 cores、~8GB RAM、無 GPU。
版本：executorch 1.6.0、torch 2.15.0+cpu、onnx 1.23.2、onnxruntime 1.32.0、transformers 5.27.1、torchao 0.18.0。
因 RAM 緊，先用 Qwen3-0.6B 冒煙。計畫中的對照是 Qwen3-1.7B，RunPod 上只補了部分（見文末），沒有跑完對照矩陣。

## 思考

假設：同一模型兩條路線，partition 覆蓋率的「數字」不可直接比——
ExecuTorch 的 delegate 是把子圖交給 XNNPACK 加速 kernel，
ONNX Runtime CPU EP 則是把全部節點認領給 CPU 執行，
100% 覆蓋是定義使然。真正可比的是：哪些 op 沒被加速、
圖切多碎、檔案大小、forward 時間。

## 過程

- ExecuTorch：官方 `export_llm` + XNNPACK，`model_class: qwen3_0_6b`。
  踩坑：wheel 內附的 qwen3 config 引用 `0_6b_config.json` 但該檔不在 wheel 裡；
  只給 model_class 會用預設 ModelArgs（dim 4096）導致 shape mismatch。
  解法：依 HF config 自寫 params JSON，把 dim、層數等對上。
  該 JSON 漏了 `rope_theta`、`use_hf_rope`、`qk_norm_before_rope`，三個欄位吃進 ET 預設。
  repo 裡現在的 `export/executorch/qwen3_0_6b_params.json` 是事後修正版，不是 12-16 那份。
  HF 下載在本機很慢（0.6B 約 15 分鐘），中途 timeout 一次、runtime restart 一次。
- ONNX：`torch.onnx.export`（dynamo 路線，需另裝 onnxscript），
  HF 模型 fp32、無 KV cache、dynamic seq。腳本 `export/onnx/export_qwen3.py`。
- 本階段沒有 ET latency。`llama::custom_sdpa` 與 `llama::update_cache`
  都在 executorch 1.6.0 pip wheel 裡，import `executorch.extension.llm.custom_ops`
  與 `executorch.kernels.quantized` 即註冊。舊稿的未測原因已作廢（見文首）。
  Phase 6 用同一 runtime 跑過這些 Qwen3 `.pte`。ONNX latency 有測。

## 結果（Qwen3-0.6B，本機 CPU）

| 路線 | 覆蓋率 | 子圖數 | 檔案 | forward |
|---|---|---|---|---|
| ExecuTorch XNNPACK bf16 | 1012/4480 = 22.6% | 226 | 1.19 GB | 本階段未測 |
| ONNX Runtime CPU EP fp32 | 2440/2440（定義使然） | 1 | 2.39 GB | median 0.337 s（seq 7、無 KV cache） |

ET 這列的覆蓋率、子圖數、檔案大小、activation memory 是圖形狀，仍然有效。
這批 0.6B `.pte` 漏了上述三個參數，算的不是 Qwen3，所以 ET 這列不是品質，也不是真正的 Qwen3 latency。ONNX 那列維持原紀錄。
舊 bf16 artifact 的 Phase 6 數字（錯誤函數，不是 bf16 品質）在
`results/phase6-qwen3-0_6b-bf16-legacy-artifact.json`：top-1 57.8%、perplexity +290.6% vs HF fp32，16 prompts／296 positions。
cache 長度：`results/phase0-executorch-qwen3-0_6b-bf16.json` 的 conditions 寫 max_seq 2048，Phase 6 寫舊 artifact 的 KV cache 是預設 128。兩份不一致，本檔不引用 cache 長度。

ET bf16 沒被委派的大宗：view_copy 672、_to_copy 618、getitem 366、
permute_copy 309，連 **aten_mm 197 個全部沒被委派**——
XNNPACK 的 bf16 matmul 路徑在這組設定下沒吃下 linear，
被委派的主要是 mul/add/rsqrt/sigmoid 這類 elementwise。
Activation memory 需求 311 MB。

ONNX 圖 2440 節點，MatMul 254、Mul 450、Add 254；
top-1 next token = 15（固定 7-token 輸入）。

原始數據：`results/phase0-*.json`。
`results/phase0-executorch-qwen3-0_6b-bf16.json` 的 `latency_note` 已作廢，以文首為準。

## 分析

以下只談圖形狀。0.6B artifact 的數值不是 Qwen3，見上節。

1. **bf16 + XNNPACK 是錯的組合**：覆蓋率 22.6% 且 matmul 全掉回 portable kernel，
   這正是 Phase 1 量化要解決的——XNNPACK 的 LLM 快路徑是量化 kernel。
2. 覆蓋率數字跨路線不可比，必須看「重 op（matmul）有沒有被加速」。
   ET 報告把這件事講得很清楚；ONNX CPU EP 沒有對應的「加速覆蓋」概念，
   要比得換 QNN/CoreML EP 才有意義（本機無此硬體，未測）。
3. 檔案大小：ET bf16 1.19GB ≈ 權重本身；ONNX fp32 2.39GB 是 dtype 選擇的結果，
   不是格式優劣。

## 1.7B 與 RunPod

本機 ONNX int8 量化 OOM（fp32 圖 + 量化同時吃 RAM），觸發 Chan 授權的
RunPod 備案：RTX A4000 Secure US$0.25/hr（RAM 31GB），跑 ONNX 0.6/1.7B
export+int8 量化+bench 與 ET 1.7B bf16/8da4w export。結果補在下方與
`results/`。總花費見 Phase 1 紀錄。
做完的是 ONNX（0.6B／1.7B）加上後來補上的 1.7B bf16 ET partition；1.7B 8da4w 中止。1.7B 沒有完成對照矩陣。

### RunPod 補充結果（2026-12-17 凌晨）

ONNX 1.7B fp32：6.89 GB、2450 節點、forward 中位約 2.85 s（pod CPU、seq 7）、top-1=15。
ET 1.7B bf16／8da4w 在這台 pod CPU 上逾時（export 環境的依賴缺失修了三輪後，8da4w 跑滿 timeout）。
bf16 partition 後來補上（見下節）；8da4w 沒有數字。0.6B 的切圖不能當成 1.7B 已跑完對照。
Pod 已 terminate，總花費 US$0.39（餘額 9.09 → 8.70），上限 US$9。

### ET 1.7B 補測（2026-12-17，Phase 2–4 的 pod 順手跑）

bf16 export 成功：覆蓋率 1012/4480 = 22.59%、226 子圖、
.pte 3,442,314,704 B、activation memory 353 MB、export 443 s。
節點數與 0.6B 完全相同（兩者都是 28 層），覆蓋率也相同——
partition 型態由層數與架構決定，不由寬度決定。
本節沒有 ET latency，也沒有 8da4w，1.7B 的對照矩陣沒有完成。
`llama::custom_sdpa` 與 `llama::update_cache` 在 pip wheel 裡，import 後即註冊。
本檔沒有這次 1.7B export 的 RoPE 參數。
8da4w 在量化+lowering 跑了 27 分鐘仍未完成（pod host load 高），
為優先完成 Mobile 階段而主動終止，未取得數字。
原始數據：`results/phase0-executorch-qwen3-1_7b-bf16.json`。
該 JSON 的 `latency_note` 已作廢，以文首為準。
