> **更正（2026-12-21）**：對照 `README.md` 與 `docs/ERRATA.md`。
> 這份紀錄沒有量測 latency。executorch 1.6.0 pip wheel 含 `llama::custom_sdpa` 與 `llama::update_cache`（import `executorch.extension.llm.custom_ops` 與 `executorch.kernels.quantized`）。R1 bf16 latency 仍未跑。
> 8da4w 的後續執行見 `docs/experiments/phase6-latency-accuracy-pareto.md`；該處精度不記入這份紀錄。
> 未改動的 ONNX export 仍然失敗。後來的 real-valued RoPE 改寫只匯出無 KV cache 的 fp32 圖，見 `docs/experiments/phase6-onnx-real-rope.md`。
> 該 fp32 圖不能取代 614,132,096 B 的 8da4w .pte。
> Hugging Face transformers 透過 Llama 4 text stack 載入此 checkpoint（complex RoPE、RoPE 後 scaleless QK-norm）。

# Phase 2: MobileLLM-R1-950M

日期：2026-12-17。狀態：**ExecuTorch 覆蓋率與檔案大小已量；這份紀錄未量
latency。未改動 modeling 的 ONNX 兩種 exporter 都失敗（原因見下）**。
環境：RunPod community RTX 3090 pod（Xeon Gold 6138 host、10 vCPU；
本機 RAM 太緊且 HF 下載慢）。版本：executorch 1.6.0、torch 2.15.0+cu132、
transformers 4.57.6、onnxruntime 1.32.0。
權重：`facebook/MobileLLM-R1-950M`（gated，FAIR NC；950M 參數、fp32
safetensors 3.80 GB、22 層、dim 1536、24/6 heads、head_dim 64、FFN 6144、
vocab 128256、QK-norm scaleless、RoPE θ=8e6、tied embedding）。
權重只放本機 `models/hf/`（gitignore），不進 repo、不再散布。

## 思考

Hugging Face transformers 透過 Llama 4 text stack 載入這個 checkpoint
（complex RoPE、RoPE 之後的 scaleless QK-norm）。
預期 partition 行為接近 Qwen3 對照組：bf16 時 matmul 委派差、8da4w 後
linear 全委派；差異點在 Llama4 的 attention 變體（QK norm、RoPE 形式）
是否產生額外非委派 op。昨晚（無權重時）的預測：bf16 ~20%、8da4w ~55%。

## 過程

- 存取：checkpoint 為 gated FAIR NC，本次 run 可下載 config 與權重
  （R1-950M/360M、MobileMoE-S-Base/SFT/QAT/PTE、R2-2.5B）。
- ExecuTorch 沒有 MobileLLM 專用 model_class，但 1.6.0 的 llama
  transformer 可直接承載：寫了轉換腳本
  `export/executorch/convert_mobile.py`（HF 命名 → ET 命名、tied output）
  與 params JSON（`mobilellm_r1_950m_params.json`：use_qk_norm、
  qk_norm_affine=false、qk_norm_before_rope=false，與 HF Llama4 的
  「RoPE 後 scaleless RMS QK-norm」一致；RoPE 兩邊都是 interleaved
  complex，q/k 列直接對應），再用官方 `export_llm`
  （model_class: llama3、KV cache、sdpa_with_kv_cache、XNNPACK
  extended_ops、max_seq/context 2048）export bf16 與 8da4w
  （group128、embedding 4,32，同 Phase 1 設定）。
  `debug.verbose: True` 才會印 delegated/non-delegated op 表。
- ONNX：fp32、eager attention、無 KV cache、opset 18。
  dynamo exporter 在轉換階段失敗：Llama4 的 complex-valued RoPE
  （freqs_cis）`aten.unsqueeze` 無 ONNX decomposition；
  legacy TorchScript exporter 則死於 `IndexError: unordered_map::at`。
  兩條都沒產出 .onnx。未改動的 export 失敗；後來的 real-valued RoPE
  改寫只匯出 fp32、無 KV cache 的圖（`export/onnx/export_r1_real_rope.py`；
  舊檔名 `rescue_r1_rope.py` 只是 deprecated shim；見
  `docs/experiments/phase6-onnx-real-rope.md`）。
  這張 fp32 圖不能取代 614 MB 的 8da4w .pte。

## 結果（ExecuTorch XNNPACK）

| 模式 | 覆蓋率（委派節點） | 子圖數 | .pte 大小 | activation memory | portable kernel calls |
|---|---|---|---|---|---|
| bf16 | 796/3482 = **22.86%** | 178 | 1,900,130,384 B（1.90 GB） | 183 MB | 1487 |
| 8da4w | 2080/3706 = **56.13%** | 268 | 614,132,096 B（614 MB） | 302 MB | 603 |

- bf16 非委派大宗：view_copy 528、_to_copy 486、getitem 288、
  permute_copy 243、_assert_scalar 180、**aten_mm 155 個全部未委派**
  （22 層 × 7 linear + output），與 Qwen3-0.6B bf16 同型態。
- 8da4w 後 linear 全數委派（portable 清單裡沒有 linear），剩下的是
  et_view 176、slice 90、mean 89、squeeze 88 等簿記 op，
  custom_sdpa 22 個仍在 portable 路徑，embedding 走 4bit 量化 op。
- 這份紀錄沒有量測 latency。R1 bf16 latency 仍未跑。8da4w 後續執行見
  `docs/experiments/phase6-latency-accuracy-pareto.md`（該紀錄的 g128
  檔案為 614,132,096 B，與上表逐 byte 相同）；該處精度不記入這份紀錄。
  量化精度這份紀錄也未測。
- 原始數據：`results/phase2-executorch-mobilellm-r1-950m-*.json`、
  `results/phase2-onnx-mobilellm-r1-950m.json`（ONNX 失敗紀錄）。

## 分析

1. 預測命中：bf16 22.86%、8da4w 56.13%，與 Qwen3-0.6B 的
   22.6% / 56.7% 幾乎重合。Llama4 的 QK-norm 沒有帶來額外
   partition 碎片——架構差異在這裡不構成部署稅，量化格式才是。
2. 真正的路線差異在 ONNX：Qwen3 兩種 exporter 都能 export，
   未改動的 R1 兩種都卡在 complex RoPE。這不是 partition 覆蓋率問題，
   是未改動的圖能不能離開 PyTorch 的問題；ExecuTorch 因為吃原生
   PyTorch 圖 + custom_sdpa，沒有走到這條失敗。後來的 real-valued
   改寫只匯出無 KV cache 的 fp32 圖，不能取代 614 MB 的 8da4w .pte。
3. 檔案大小：8da4w 614 MB 對 950M 參數約 0.65 B/param
   （含 embedding 4bit 與 per-group scale），bf16 1.90 GB
   就是權重本身。
