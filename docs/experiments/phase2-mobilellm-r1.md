# Phase 2: MobileLLM-R1

日期：2026-12-17。狀態：**卡在 gated 權重，未實測**。

## 思考

MobileLLM-R1 是 Llama4 架構（Chan 已在 vLLM 做原生支援並 GPU 驗證）。
ExecuTorch 有 Llama4 export 支援，預期 partition 行為接近 Qwen3 對照組：
bf16 時 matmul 委派差、8da4w 後 linear 全委派；差異點在 Llama4 的
attention 變體（QK norm、RoPE 形式）是否產生額外非委派 op。

## 過程

- 查本機：無 Mobile 家族權重或 config 快取（HF cache 只有 Qwen3-0.6B）。
- 權重為 gated（FAIR Noncommercial Research License），
  依約束不使用舊 token、不繞過 gated，故本 phase 無法 export。
- 已備好：export 流程與 Phase 0 相同（params JSON 依 config 填寫、
  8da4w config），拿到權重存取後可直接套用。

## 結果

無實測數字。預測（標示為預測）：覆蓋率型態同 Qwen3，
bf16 ~20%、8da4w ~55%，非委派大宗為 view/getitem 簿記 op 與 custom_sdpa。

## 分析

卡點是存取不是技術。下一步：Chan 以自己的 HF 帳號申請/確認
MobileLLM-R1 存取後，把權重放本機（不進 repo），重跑 Phase 0/1 流程。
