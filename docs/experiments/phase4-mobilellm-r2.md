> **更正（2026-12-21）**：對照 `README.md` 與 `docs/ERRATA.md`。
> 覆蓋率與 .pte 大小仍是圖的事實。這份紀錄沒有 R2 的 latency 或精度。
> executorch 1.6.0 pip wheel 含 `llama::custom_sdpa` 與 `llama::update_cache`。
> ExecuTorch 1.6 的 llama `Transformer.forward` 丟掉 `normalize_tok_embeddings` 與 `output_soft_cap_temp`（ModelArgs 有這兩個欄位）。這份 .pte 不算 R2。
> 有 Android 裝置時，這份 artifact 仍然是另一個函數。
> Phase 6 對 HF reference 的 ablation：拿掉 logit soft cap 時 top-1 仍 100%，perplexity 149.5 → 446.5；拿掉 embedding norm 後 top-1 降到 6.4%，perplexity 暴增（`docs/experiments/phase6-latency-accuracy-pareto.md`）。那些數字不是這份紀錄量的。

# Phase 4: MobileLLM-R2-2.5B

日期：2026-12-17。狀態：**ExecuTorch 覆蓋率與檔案大小已量（embedding norm
與 logit soft cap 被丟掉，.pte 不算 R2）；ONNX 兩種 exporter 都失敗**。
環境同 Phase 2（RunPod pod，executorch 1.6.0）。
權重：`facebook/MobileLLM-R2-2.5B`（gated，FAIR NC；2.49B 參數、
bf16 safetensors 4.99 GB、32 層、dim 2048、32/8 heads、head_dim 64、
FFN 8192、vocab 202048、tied embedding）。權重只放本機
`models/hf/`（gitignore），不進 repo、不再散布。

## 思考

R2 是四個模型裡架構最非標準的：
channel-wise gated residual（alpha*x + beta*branch，alpha²+beta²=1）、
attention output gate（qkv 投影多出 og 分支）、learnable scales、
embedding normalization、output soft cap、norm weight 以 gamma-1 儲存。
昨晚的預期：這些設計沒有現成 fused op，partition 會比 R1/Qwen3
碎得多，非委派 op 出現在計算路徑上而非簿記。

## 過程

- 意外發現：ExecuTorch 1.6.0 的 llama transformer 已經內建
  R2 的大部分機制（ModelArgs 有 use_residual_gate、
  use_attn_o_gate、use_attn_o_norm、use_ffn_learnable_scales、
  norm_zero_centered_gamma、scale_query_by 等欄位，
  NormPreservingResidualConnection 的 temperature/eps 預設
  0.3/1e-3 與 R2 config 相同）。所以跟 R1 一樣走
  `convert_mobile.py` + params JSON + 官方 `export_llm`：
  qkv_proj 切成 wq/wk/wv/og、gate 參數原樣對應、
  scale_query_by = scale_query_base/√head_dim。
- **已知缺口（誠實標示）**：`normalize_tok_embeddings` 與
  `output_soft_cap_temp` 在 ModelArgs 有欄位，但 1.6.0 的
  Transformer.forward 沒有套用——這次 export 靜默丟掉了
  embedding norm 與 logit soft cap。覆蓋率與檔案大小幾乎不受影響
  （兩個 elementwise op），這些仍是圖的事實。這份 .pte 不算 R2。
  Phase 6 對 HF reference 的 ablation（這份紀錄未量）：拿掉 logit
  soft cap 時 top-1 仍 100%，perplexity 149.5 → 446.5；拿掉
  embedding norm 後 top-1 對完整模型降到 6.4%，perplexity 暴增
  （`docs/experiments/phase6-latency-accuracy-pareto.md`）。
- ONNX：fp32、eager、opset 18。dynamo exporter 死在 complex
  RoPE（freqs_cis 的 aten.index 無 decomposition，同 R1）；
  legacy exporter 死在 `aten::rms_norm` 不支援 opset 18
  （R2 modeling 直接呼叫 F.rms_norm）。兩條都沒產出 .onnx。

## 結果（ExecuTorch XNNPACK）

| 模式 | 覆蓋率（委派節點） | 子圖數 | .pte 大小 | activation memory | portable kernel calls |
|---|---|---|---|---|---|
| bf16 | 2340/7708 = **30.36%** | 514 | 4,990,951,888 B（4.99 GB） | 285 MB | 2893 |
| 8da4w | 4588/7360 = **62.34%** | 516 | 1,547,667,968 B（1.55 GB） | 487 MB | 1065 |

- bf16 非委派大宗：_to_copy 1346、view_copy 992、getitem 738、
  permute_copy 385、_assert_scalar 260、**aten_mm 257 全部未委派**
  （32 層 × 8 linear（含 og）+ output）、mean 225。
  portable 側還有 sigmoid 32（o-gate）、add.Scalar 32
  （gamma-1 的 +1）、mul 193。
- 8da4w 後 linear 257 全委派，sigmoid/mul/add 也全進 delegate，
  portable 只剩 et_view 320、mean 225、slice 130、squeeze 128
  等簿記 + custom_sdpa 32。子圖數 514→516 幾乎不變，
  但每段子圖吃下的節點變多（覆蓋率 30%→62%）。
- export 時間：bf16 668 s、8da4w 2340 s（pod CPU，含量化）。
- 這份紀錄沒有量測 latency 或精度。有 Android 裝置時，這份 .pte
  仍然不算 R2。覆蓋率與大小只描述圖。
- 原始數據：`results/phase4-executorch-mobilellm-r2-2p5b-*.json`、
  `results/phase4-onnx-mobilellm-r2-2p5b.json`。

## 分析

1. 預期只對一半。子圖數確實碎得多（514 vs R1 的 178/268、
   Qwen3 的 226/340；每層約 16 段），這是 gated residual +
   o-gate + learnable scale 把圖切碎的證據。但覆蓋率反而
   比 R1/Qwen3 高（bf16 30.36% vs ~23%、8da4w 62.34% vs
   ~56%）——因為 R2 多出來的 elementwise 計算（gate 的
   sigmoid/mul/add、norm 的 rsqrt）正是 XNNPACK 吃得下的 op，
   分子分母一起變大。**碎片化與覆蓋率是兩件事**：
   這份圖的碎片在子圖切換次數，不在 fallback 比例。
   覆蓋率與子圖數只描述圖。
2. bf16 的 sigmoid（o-gate）掉回 portable、8da4w 後被委派，
   再次印證 Phase 1 結論：量化不只是壓大小，是讓加速器
   吃得下圖的前提，連帶把周邊 elementwise 一起拉進去。
3. ONNX 兩種 exporter 分別死在 complex RoPE 與 rms_norm，
   與未改動的 R1、以及 MoE 一樣，這份紀錄沒有產出 .onnx。
   ExecuTorch 有產出 .pte；覆蓋率與大小是圖的事實，這份 .pte 不算 R2。
   差別不在模型大小，在 exporter 對非標準圖的容忍度。
4. 是否值得寫 custom op：以 8da4w 的 portable 構成看，
   剩下的是簿記 op + custom_sdpa，沒有明顯的計算熱點
   掉在外面。embedding norm / soft cap 被丟掉後，這份 .pte
   不算 R2；補上這兩個 op（或等 ET 上游）優先於寫 custom op。
