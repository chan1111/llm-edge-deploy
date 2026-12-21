# 設計文件：小模型端側部署的 Graph Partition 實驗

狀態：這是 2026-12-16 的設計；執行已做到 Phase 7（2026-12-18）。現行結論見 README.md 與 docs/ERRATA.md。Scaffold 不在進行中。
日期：2026-12-16

## 實際跑了什麼

第 1–9 節保留當時的問題與方法。實際跑完的內容如下。

- 完成的對照組是 Qwen3-0.6B。Qwen3-1.7B 只有 bf16 的 ExecuTorch partition，加上 ONNX fp32/int8；1.7B 的 8da4w export 中止，沒有完成。
- MobileLLM-R1、MobileLLM-R2、MobileMoE 的 partition 紀錄都在。
- Phase 5 加上 LiteRT、llama.cpp，以及 QNN compile-only。
- Phase 6 加上 x86 的 latency 與 accuracy。
- Phase 7 用模擬解釋 R1 的量化損失，並解釋 decode 隨 context 的曲線。
- 端側 NPU latency 從未量測。

## 1. 這個專案要回答什麼問題

同一個小語言模型，用 ExecuTorch 和 ONNX 兩條路線部署到端側時：

1. 計算圖被「切給加速器」的程度差多少？（delegate / Execution Provider 覆蓋率）
2. 哪些 op 掉回 CPU？為什麼？（形狀不支援、量化格式不對、非標準架構）
3. 量化（INT4/INT8）後精度損失多少？兩條路線的量化方案差在哪？
4. 模型體積、TTFT、decode 速度、記憶體佔用，各差多少？
5. 什麼情況下選哪條路線？

學習目標：理解「export 時把 graph 編譯好、切好給各個加速器」實際怎麼運作，
以及模型架構設計（標準 vs 非標準 op）如何影響端側部署難度。
這是 vLLM 伺服器端經驗的對應面：伺服器端調 batching/kernel，
端側調 partition/量化。

## 2. 背景概念（實驗要驗證的理解）

- ExecuTorch：PyTorch 專屬，export 時（電腦上）用 partitioner 把子圖
  委派給各 backend（XNNPACK CPU、QNN、Core ML 等）並編譯成 .pte，
  手機上 runtime 極小。
- ONNX：跨框架交換格式，ONNX Runtime 載入時由 Execution Provider
  現場認領子圖（近年有 offline 編譯 EPContext 往編譯期靠）。
- 共同的坑：圖切太碎 → CPU/NPU 來回搬資料吃掉加速收益；
  量化格式綁 backend，同一模型給不同晶片要各 export 一份；
  非標準 op 掉回 CPU 成為瓶頸。

## 3. 模型選擇（由易到難的梯度）

| 順序 | 模型 | 為什麼選它 | 預期難度 |
|---|---|---|---|
| 1 | Qwen3-1.7B | 兩條路線都有官方 recipe，對照組，先跑通 pipeline | 低 |
| 2 | MobileLLM-R1 | Hugging Face 以 Llama 4 text stack 載入（complex RoPE、QK-norm），因此 ONNX export 與 ExecuTorch 的 llama transformer 都會被這套架構壓到 | 中 |
| 3 | MobileMoE-S | Meta 已有官方 INT4 QAT + model.pte（約 953 MB、ExecuTorch 1.6.0、Android arm64）：重現官方 export、拆解 partition/INT4 佈局，再對照 ONNX 路線卡在哪 | 中高 |
| 4 | MobileLLM-R2（進階） | gated residual、attention output gate、soft cap 等非標準設計，量化「切不乾淨」的代價 | 高 |

Mobile 家族權重為 gated repo，export 前需處理存取；
權重不進 repo，.gitignore 排除，文件只記錄取得方式。

## 4. Backend 策略（誠實面對硬體現實）

手邊沒有手機 NPU，分兩層：

- 第一層（本機實測）：ExecuTorch XNNPACK（CPU）vs ONNX Runtime CPU EP。
  比量化與圖優化本身，latency/體積/精度都是真數字。
- 第二層（export + 覆蓋率分析，不需真機）：QNN delegate 的 partition 報告
  可在 Linux host 產生，但需 QAIRT SDK、Android NDK、source build 並先選
  目標 SoC，獨立成有時間盒（半天上限）的選配 phase，卡住記錄卡點回主線。
  CoreML 需要 macOS + Xcode，這台 Linux 做不了，標為有 Mac 才做的選配。
  真機 latency 等有裝置再補，文件誠實標示未實測。

不宣稱任何未實測的 NPU 效能數字。

## 5. 量測項目

每個模型 × 每條路線，記錄：

- Delegate/EP 覆蓋率：被委派的 op 數占比、估計 FLOPs 占比
- 子圖數量：切碎程度（越少越大越好）
- 掉回 CPU 的 op 清單與原因分類
- 模型檔案大小（BF16 / INT8 / INT4）
- 精度：固定 prompt 集的輸出一致性（top-1 match、logprob 差），
  條件允許加 perplexity
- 效能（CPU）：TTFT、decode tok/s、峰值記憶體
- Export 過程的失敗與 workaround（過程紀錄的一部分）

## 6. 實驗步驟（每階段可獨立停）

1. Phase 0：環境與對照組。裝 ExecuTorch + ONNX Runtime，
   Qwen3-1.7B 兩條路線各 export 一次，跑通量測腳本。
2. Phase 1：量化對照。同一模型 INT8/INT4，精度與體積/速度取捨。
3. Phase 2：MobileLLM-R1。架構差異如何影響 partition。
4. Phase 3：MobileMoE-S。MoE op 覆蓋率與記憶體問題。
5. Phase 4（進階）：MobileLLM-R2。非標準 op 的代價，
   評估 custom op 值不值得寫。
6. 每階段結束寫實驗紀錄，更新 README 結論表。

時間預算（原始估計，不是現況）：每週約 3 小時，Phase 0–1 約兩週，之後每模型一至兩週。
本機 CPU 執行，不需 GPU 預算。

## 7. Repo 結構（規劃）

```
llm-edge-deploy/
├── README.md              # 問題、結論表、如何重現（英文，履歷用）
├── docs/
│   ├── DESIGN.zh-TW.md    # 本文件
│   ├── CONCEPTS.md        # partition/delegate/EP 概念筆記
│   └── experiments/       # 每階段實驗紀錄：思考、過程、結果、分析
├── export/
│   ├── executorch/        # 各模型 export 腳本
│   └── onnx/              # 各模型 export 腳本
├── bench/                 # 量測腳本（覆蓋率、latency、精度）
├── results/               # 原始數據 CSV/JSON（不含權重）
└── .gitignore             # 權重、.pte、.onnx 大檔排除
```

文件原則：思考、分析、過程、結果分開寫；
每個數字標明量測條件；未實測的明說未實測；
結論寫成自己能 defend 的版本。

## 8. 風險與限制

- ExecuTorch 版本迭代快，API 可能變動，鎖定版本並記錄。
- Mobile 權重 gated，存取中斷時 Phase 2 之後暫停，
  Phase 0–1 用公開模型不受影響。
- CPU 數字不能外推到 NPU，結論只談 partition 與量化，
  不談真機效能排名。
- Mobile 權重為 FAIR Noncommercial Research License、gated：權重與 .pte
  不進 repo、不再散布，實驗定位個人研究/學習。官方 .pte 對應 ExecuTorch
  1.6.0，版本鎖定並記錄，不與其他版本混比 latency。
- MoE export 可能需要 custom op，Phase 3 可能卡住，
  卡住本身也是實驗結果，記錄原因即可。

## 9. 已決定（2026-12-16）

- Repo 名稱：llm-edge-deploy
- 對照組模型：Qwen3-1.7B（2026-12-16 的決定；跑完的對照組是 Qwen3-0.6B，見「實際跑了什麼」）
- README 英文為主，設計文件中文
