# Phase 0: Qwen3 對照組 — ExecuTorch vs ONNX

日期：2026-12-16/17。環境：本機 Linux、Python 3.12、4 cores、~8GB RAM、無 GPU。
版本：executorch 1.6.0、torch 2.15.0+cpu、onnx 1.23.2、onnxruntime 1.32.0、transformers 5.27.1、torchao 0.18.0。
因 RAM 緊，先用 Qwen3-0.6B 冒煙；1.7B 在 RunPod 上補（見文末）。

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
  解法：依 HF config 自寫 params JSON（`export/executorch/qwen3_0_6b_params.json`）。
  HF 下載在本機很慢（0.6B 約 15 分鐘），中途 timeout 一次、runtime restart 一次。
- ONNX：`torch.onnx.export`（dynamo 路線，需另裝 onnxscript），
  HF 模型 fp32、無 KV cache、dynamic seq。腳本 `export/onnx/export_qwen3.py`。
- ET .pte 本機 Python runtime 載入失敗：缺 `llama::custom_sdpa` /
  `llama::update_cache` kernel（pip 版 runtime 未含 LLM custom ops）。
  故 ET latency 未測，不造假。ONNX latency 有測。

## 結果（Qwen3-0.6B，本機 CPU）

| 路線 | 覆蓋率 | 子圖數 | 檔案 | forward |
|---|---|---|---|---|
| ExecuTorch XNNPACK bf16 | 1012/4480 = 22.6% | 226 | 1.19 GB | 未測（custom op 缺失） |
| ONNX Runtime CPU EP fp32 | 2440/2440（定義使然） | 1 | 2.39 GB | median 0.337 s（seq 7、無 KV cache） |

ET bf16 沒被委派的大宗：view_copy 672、_to_copy 618、getitem 366、
permute_copy 309，連 **aten_mm 197 個全部沒被委派**——
XNNPACK 的 bf16 matmul 路徑在這組設定下沒吃下 linear，
被委派的主要是 mul/add/rsqrt/sigmoid 這類 elementwise。
Activation memory 需求 311 MB。

ONNX 圖 2440 節點，MatMul 254、Mul 450、Add 254；
top-1 next token = 15（固定 7-token 輸入）。

原始數據：`results/phase0-*.json`。

## 分析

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

### RunPod 補充結果（2026-12-17 凌晨）

ONNX 1.7B fp32：6.89 GB、2450 節點、forward 中位約 2.85 s（pod CPU、seq 7）、top-1=15。
ET 1.7B bf16/8da4w export 在 pod CPU 上逾時未完成（依賴缺失修了三輪後
8da4w 跑滿 timeout），誠實記錄為未完成；0.6B 的 ET 結論不自動外推到 1.7B。
Pod 已 terminate，總花費 US$0.39（餘額 9.09 → 8.70），遠低於 US$9 上限。

### ET 1.7B 補測（2026-12-17，Phase 2–4 的 pod 順手跑）

bf16 export 成功：覆蓋率 1012/4480 = 22.59%、226 子圖、
.pte 3,442,314,704 B、activation memory 353 MB、export 443 s。
節點數與 0.6B 完全相同（兩者都是 28 層），覆蓋率也相同——
partition 型態由層數與架構決定，不由寬度決定。
8da4w 在量化+lowering 跑了 27 分鐘仍未完成（pod host load 高），
為優先完成 Mobile 階段而主動終止，未取得數字，不假裝完成。
原始數據：`results/phase0-executorch-qwen3-1_7b-bf16.json`。
