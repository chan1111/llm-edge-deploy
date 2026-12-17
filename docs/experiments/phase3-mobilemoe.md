# Phase 3: MobileMoE-S 官方 PTE 拆解

日期：2026-12-17。狀態：**卡在 gated 權重，未實測**；文件拆解如下。

## 思考

Meta 已釋出 `facebook/MobileMoE-S-PTE`：INT4 QAT checkpoint +
打包好的 ExecuTorch program（model.pte 約 953 MB、ExecuTorch 1.6.0、
Android arm64、gated、FAIR NC）。Phase 3 定位是重現官方 export
並拆解 partition，對照 ONNX 路線，而不是從零發明 MoE op。
本機已裝 executorch 1.6.0，與官方 .pte 版本一致，這點已對齊。

## 過程

- 本機無 MobileMoE 權重；gated，依約束不繞過。
- 文件面拆解（來自官方 repo 說明與 ExecuTorch 文件，2026-12-16 查證）：
  - .pte 比 safetensors 大約三分之一，多出的是 INT4 kernel 的 per-group 資料
    （scale/zero-point 佈局），這是量化格式綁 backend 的具體例子。
  - ExecuTorch quantized MoE custom op：INT4 weight + INT8 dynamic activation
    fused MoE FFN，routing 支援 sigmoid + biased top-k + renormalize × route_scale，
    與 Chan 在 vLLM 實作 MobileMoE 的公式相同。
  - 目標 Android arm64 CPU（XNNPACK 路線），不是 NPU delegate。

## 結果

無實測數字。已知官方數字：model.pte 約 953 MB。
對照 Phase 1：Qwen3-0.6B 8da4w .pte 407 MB；
MobileMoE-S 總參數大得多但每 token 只啟用少數 expert，
953 MB 反映的是「全部 expert 權重都要在裝置上」的 MoE 端側成本。

## 分析

ONNX 路線對照預測：ONNX 沒有對應的 quantized MoE fused op，
export 會拆成 Gather/MatMul 逐 expert 計算或需要 custom op，
partition 覆蓋與 latency 都會輸 ET 官方路線——這正是
「框架對新架構的支援速度」差距的案例。待權重存取後實測驗證。
