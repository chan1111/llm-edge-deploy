# Phase 4: MobileLLM-R2

日期：2026-12-17。狀態：**卡在 gated 權重，未實測**；架構分析如下。

## 思考

R2 是四個模型裡架構最非標準的（Chan 在 vLLM clean-room 實作時確認）：
channel-wise gated residual（alpha*x + beta*branch，alpha²+beta²=1）、
attention output gate（qkv 投影多出 og 分支）、learnable scales、
embedding normalization、output soft cap、norm weight 以 gamma-1 儲存。
預期這些設計在 ExecuTorch/ONNX 都沒有現成 fused op，
partition 會比 R1/Qwen3 碎得多，非委派 op 出現在計算路徑上而非簿記。

## 過程

- 本機無權重；gated，依約束不繞過。無 export 嘗試。
- 架構面預測的非委派熱點：
  - gated residual：elementwise mul/add 本身可委派，但 alpha/beta 的
    逐 channel scale 佈局可能迫使 transpose/view 插入，切碎子圖。
  - output gate：sigmoid + mul 可委派；qkv 切分（slice）是非委派簿記。
  - soft cap：tanh 類 op，XNNPACK 支援有限，可能掉回 portable。
  - gamma-1 norm：export 時可 folding 回標準 RMSNorm，不應成為瓶頸。

## 結果

無實測數字，以上為架構分析與預測，標示清楚。

## 分析

R2 的學習價值在「非標準架構的部署稅」：同樣參數量，
partition 碎片化與 portable fallback 比例預期明顯高於 R1。
是否值得寫 custom op，要等拿到權重、量到 fallback 佔比與 latency 再決定，
不在沒有數據時先投入。
