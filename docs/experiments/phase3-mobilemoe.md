> **更正（2026-12-21）**：對照 `README.md` 與 `docs/ERRATA.md`。
> 真機 latency 仍未測：沒有 Android 裝置。官方 .pte 目標是 arm64 CPU。
> 官方 .pte 在 x86 pip runtime 執行不了：torchao kernels `_shared_embedding_4bit` 與 `_linear_8bit_act_4bit_weight` 不在該 runtime。
> 這是 Phase 6 記下的，這份紀錄沒有重跑；見 `docs/experiments/phase6-latency-accuracy-pareto.md`。
> 子圖數、portable op 與檔案大小仍是拆解結果。

# Phase 3: MobileMoE-S 官方 PTE 拆解 + 重現

日期：2026-12-17。狀態：**官方 .pte 拆解完成、export 重現 byte-identical；
ONNX 兩種 exporter 都失敗**。
環境同 Phase 2（RunPod pod，executorch 1.6.0）。
權重：`facebook/MobileMoE-S-PTE`（gated，FAIR NC；272M active / 1.3B total、
20 層、dim 768、60 routed experts、top-4 sigmoid routing + shared expert、
INT4 QAT group32）與 `facebook/MobileMoE-S-SFT`（bf16 safetensors 2.53 GB，
供 ONNX 對照）。權重只放本機 `models/hf/`（gitignore），不進 repo。

## 思考

Meta 已釋出 `facebook/MobileMoE-S-PTE`：INT4 QAT checkpoint +
打包好的 ExecuTorch program（model.pte 953 MB、ExecuTorch 1.6.0、
Android arm64）。Phase 3 定位是重現官方 export 並拆解 partition，
對照 ONNX 路線，而不是從零發明 MoE op。
預測（昨晚）：ONNX 沒有對應的 quantized MoE fused op，export 會拆成
Gather/MatMul 逐 expert 計算或需要 custom op，partition 與 latency
都輸 ET 官方路線。

## 過程

- 官方 .pte 拆解：寫了 `bench/pte_inspect.py`，用
  `executorch.exir._serialize.deserialize_pte_binary` 解析 .pte 的
  execution plan（不需 runtime / 真機）：數 delegated 子圖、
  portable kernel calls 與 op 分佈。先在 Qwen3-0.6B .pte 上驗證
  （226 子圖、activation memory 與 Phase 0 紀錄一致）。
- 重現：直接跑官方 repo 附的 `export_pte.py`
  （`--model mobilemoe-s-qat`，INT4 codes/scales 原樣打包進
  torchao low-bit kernel 佈局 + `llama::quantized_moe_ffn`）。
- ONNX 對照：MobileMoE-S-SFT（trust_remote_code 自帶 modeling）、
  fp32、eager、opset 18。dynamo exporter 死在 expert forward 的
  data-dependent 分支 `if not mask.any():`（GuardOnDataDependentSymNode）；
  legacy exporter 死於 `IndexError: unordered_map::at`。
  連圖都出不來，談不上 Gather/MatMul 拆解——預測方向對，
  但卡點比預測更早。

## 結果

官方 model.pte：**953,349,776 B**，sha256
`65bb4ba7…b534fa`。重現 export（246 s）產出的 .pte
**與官方 byte-identical**（同大小、同 sha256）。

forward plan partition（pte_inspect 實測）：

| 項目 | 數字 |
|---|---|
| XNNPACK delegated 子圖 | **204** |
| portable kernel calls | 812 |
| activation memory（non-const buffer） | 353,402,944 B（353 MB） |
| max_seq / context | 640 / 8192（官方 export 參數） |

portable op 大宗：et_view 262、
**torchao::_linear_8bit_act_4bit_weight 141**
（20 層 ×（wq/wk/wv/wo + shared expert w1/w3/w2）+ output）、
slice_copy 82、mean 81、squeeze 80、select 42、_local_scalar_dense 41、
llama::update_cache 40、llama::custom_sdpa 20、
**llama::quantized_moe_ffn 20**（每層一個 fused MoE FFN）、
torchao::_shared_embedding_4bit 1。

注意：.pte 裡看不到 XNNPACK 子圖內部的節點數，所以沒有
「委派節點覆蓋率 %」這個數字（export_pte.py 的路徑也不印 op 表，
verbose 重跑確認過）。能講的是子圖數與 portable 側的構成。

latency 未測（無 Android 裝置；官方目標 arm64 CPU）。
官方 .pte 在 x86 pip runtime 執行不了：torchao kernels
`_shared_embedding_4bit` 與 `_linear_8bit_act_4bit_weight` 不在該
runtime（Phase 6 所記，這份紀錄未跑；見
`docs/experiments/phase6-latency-accuracy-pareto.md`）。
原始數據：`results/phase3-mobilemoe-s-pte-official.json`、
`results/phase3-onnx-mobilemoe-s-sft.json`。

## 分析

1. **重活不在 XNNPACK delegate 裡**：141 個 INT4 linear 與 20 個
   quantized_moe_ffn 都是 portable custom op（torchao / llama
   kernel），XNNPACK 的 204 個子圖接的是 norm/elementwise 這類
   周邊計算。這跟 Phase 1 的 8da4w 不同——那邊 linear 是被
   XNNPACK 量化 kernel 委派的。官方路線的效能關鍵在 custom
   kernel 品質，不在 delegate 覆蓋率。
2. 953 MB 對 1.3B total 參數約 0.73 B/param；QAT safetensors
   714 MB，.pte 多出的約三分之一是 INT4 kernel 的 per-group
   scale 佈局（官方文件說法，數字吻合）。MoE 端側成本就是
   「全部 expert 權重都要在裝置上」：active 只有 272M，
   檔案卻比 R1-950M 的 8da4w（614 MB）還大。
3. ONNX 路線連 export 都過不了（data-dependent expert 路由 +
   自帶 modeling code）。要走 ONNX 得先改寫 modeling
   （拿掉 mask.any 分支、把 routing 寫成靜態形狀），
   然後還要面對沒有 fused quantized MoE op 的問題。
   「框架對新架構的支援速度」差距在這裡是實測，不是推測。
