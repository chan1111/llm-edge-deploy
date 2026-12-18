# Phase 7: R1 8da4w 量化損失主因定位（fake-quant sensitivity）

日期：2026-12-18。環境：本機 x86（RAM ~8GB）、torch 2.15.0+cpu、
transformers 4.57.6、torchao 0.18.0、executorch 1.6.0（僅對照 Phase 6
實測，未重新 export）。Accuracy：`bench/prompts.jsonl` 16 題（EN/zh-TW）、
355 個 teacher-forcing positions、reference = HF fp32（ppl 154.77，
與 Phase 6 逐位相同）。花費 US$0。腳本：`bench/r1_quant_sensitivity.py`；
數字：`results/phase7-r1-quant-loss.json`；圖：
`docs/assets/phase7_r1_quant_loss.svg`（`bench/make_phase7_charts.py`）。

一句話結論：**主因是 MLP 的 down_proj 4bit 權重量化（單獨量化就
+40.9% ppl、MLP 整體 +45.7%，g128 時 MLP +222.7%），不是 embedding
（+5.2%，且損失全在輸入側、tied head 側約 0）；activation int8 是
次要放大項，down_proj 輸入的 activation outlier 是兩者共同的放大器。**

## 方法

不 export ET，直接在 HF fp32 模型上做 fake-quant（量化後反量化回
fp32 權重、原地替換、量完從 safetensors mmap 還原），逐類開關：

- 權重：int4 groupwise 對稱 scale-only，用 torchao 自己的 HQQ scale
  搜尋（`_choose_qparams_and_quantize_scale_only_hqq`，qmin=-8、
  qmax=7）。這正是 ET 1.6 llama 量化路徑對 linear
  （`Int8DynamicActivationIntxWeightConfig`、
  `intx_choose_qparams_algorithm="hqq_scale_only"`）與 embedding
  （`EmbeddingQuantHandler` → `IntxWeightOnlyConfig`，同演算法；
  設定 `embedding_quantize: 4,32`，所以 g32/g128 兩組 embedding
  都是 4bit g32，差的只有 linear group size）用的方法，不是自創的
  RTN 近似。
- Activation（對照組）：dynamic per-token 對稱 int8
  （scale = max_abs/127，clamp [-128,127]）套在所有 transformer
  Linear 輸入，lm_head 除外（對齊預設 8da4w 輸出路徑的假設）。
- 組別：全量化（weight-only / weight+act × g32/g128）、
  activation-only、只量化單一類別（embedding tied／只輸入側／
  只 head 側——記憶體中解綁分開量；attention、MLP、以及
  q/k/v/o/gate/up/down 各自）、留一類 fp32（其餘全量化）、
  逐層區塊（linear 與 down_proj 分別按 0–5/6–11/12–17/18–21）。
- 輔助統計：每類權重的量化相對 RMSE 與分佈（std、max/std、kurtosis）、
  每個 Linear 輸入的 activation outlier 統計（max/RMS、kurtosis、
  outlier channel 占比）。
- Qwen3-0.6B 同方法對照一組（權重已在本機 HF cache，未下載）。

## 模擬 vs ET 實測（先驗證模擬可信，再談分離）

| 組 | 模擬 weight-only | 模擬 weight+act | ET 實測（Phase 6） |
|---|---|---|---|
| R1 g32 | +77.9% / top-1 53.5% | +128.6% / 50.7% | **+92.6% / 52.7%** |
| R1 g128 | +247.4% / 40.0% | +334.0% / 36.1% | **+296.7% / 38.0%** |
| Qwen3 g32 | +1.9% / 74.0% | +8.7% / 74.0% | **+5.4% / 75.0%** |
| Qwen3 g128 | +27.0% / 72.3% | +46.6% / 69.9% | **+48.8% / 70.6%** |

權重 fake-quant 單獨就解釋 R1 約 84% 的 ppl delta（g32、g128 皆然；
以 log-ppl 計約 88–90%），top-1 也接近。加上 activation 模擬反而
overshoot ET，代表 ET 的 activation 路徑比「所有 Linear 輸入
per-token 對稱 int8」溫和——可能原因包括 delegate partition 後部分
op 走 portable fp32（coverage 56.13% 是 node 數）、XNNPACK dynamic
quant 的 scale 細節、artifact 內 scale 精度（fp16）等，本實驗沒有
分辨這幾者。結論方向不受影響：**損失主體在權重量化，activation
是放大項而非主因**（activation-only 模擬 R1 +23.4%、Qwen3 +3.8%）。

## 逐類 sensitivity（R1，只量化該類、其餘 fp32，g32）

| 類別 | ppl Δ | top-1 |
|---|---|---|
| **MLP 整體** | **+45.7%** | 62.5% |
| **mlp down** | **+40.9%** | 71.0% |
| attention 整體 | +21.0% | 72.1% |
| attn v | +9.5% | 82.3% |
| embedding（tied 兩側） | +5.2% | 87.0% |
| embedding 只輸入側 | +5.8% | 87.0% |
| embedding 只 head 側 | −0.3% | 93.2% |
| attn o | +4.7% | 80.6% |
| attn k | +2.6% | 94.4% |
| mlp gate | +1.6% | 82.8% |
| mlp up | +0.6% | 82.3% |
| attn q | +0.3% | 89.3% |
| activation int8 only | +23.4% | 71.5% |

留一類 fp32（其餘全量化 g32，全量化基準 +77.9%）：MLP 留 fp32 →
+24.6%（恢復最多）；attention 留 fp32 → +50.4%；embedding 留
fp32 → +63.0%。兩個方向一致：MLP ≫ attention > embedding。

g128 的跳升也幾乎全是 MLP：只量化 MLP g128 就 +222.7%（g32 時
+45.7%）；只量化 attention g128 為 +9.6%（ppl 比 g32 的 +21.0%
還小、但 top-1 62.3% 比 g32 的 72.1% 差——小樣本非單調，見邊界）。

逐層區塊（只量化該區塊 linear，g32）：0–5 層 +29.1%、6–11 層
+35.4%、12–17 層 +8.2%、18–21 層 −11.3%。只量化 down_proj 的
區塊：0–5 +11.6%、**6–11 +21.7%**、12–17 +1.8%、18–21 +2.4%。
損失集中在前半段層，6–11 層的 down_proj 是單一最大區塊。

## 為什麼是 down_proj（輔助證據）

- 量化誤差本身各類相近：g32 相對 RMSE 全部在 8.9–10.8%
  （down 9.2%、embedding 9.8%），不是 down 權重特別難量化。
- down_proj 輸入（SiLU(gate)·up）activation outlier 極端：
  max/RMS 中位數 104（其他類別 12–25）、kurtosis 中位數約 1863
  （其他 11–35），最差 layer 2 max/RMS 375、kurtosis 約 139k。
  輸入維度上少數 channel 支配輸出，group 量化在這些 channel 的
  權重誤差被直接放大；per-token int8 activation 也被 outlier
  決定 scale、其餘 channel 被壓碎——同一個放大器同時傷權重與
  activation 兩條路徑。
- down 權重 max/std = 48.6，是各類最高（o_proj 41.1、其餘
  13–24），尾部重。
- Qwen3 對照：down 輸入 max/RMS 中位數 85.6、kurtosis 中位數
  466，outlier 較輕；且 Qwen3 只量化 MLP g32 為 −3.2%（小樣本
  噪聲量級）、embedding +3.1%、attention +3.4%，沒有單一主導類別。
  兩模型量化相對 RMSE 相近（~9%），差別在模型對誤差的放大，
  不在量化器。R1 reference ppl 154.8 vs Qwen3 24.9 也顯示 R1 在
  這組 prompt 上 margin 小得多（絕對值含 prompt/模型特性，只作
  相對解讀）。

實務含義（未驗證、供下一步）：若要救 R1 的 8da4w，優先序是
down_proj 混合精度（例如 down 留 8bit 或更小 group、或對 down
輸入做 activation 平滑/裁剪），而不是 embedding；只把 group 從
128 改 32 救不回來（ET 實測仍 +92.6%），因為 g32 下 down 單獨
就 +40.9%。本實驗未做混合精度 export 驗證。

## 誠實邊界

- Fake-quant 模擬 ≠ ET artifact：權重演算法與 export 對齊，但
  activation 模擬 overshoot、scale 精度與 delegate partition 未
  建模；84% 是「權重解釋比例」的量級證據，不是逐項帳目。
- 樣本小（16 題、355 positions）：大效應（down/MLP）排序可信，
  小 delta 不可信——非單調實例：attention g128 ppl 優於 g32 但
  top-1 更差；18–21 層只量化 ppl −11.3%；Qwen3 只量化 MLP
  −3.2%。ppl 被少數 position 支配。
- Activation 統計只在這 16 題上量，outlier 數字是相對比較證據，
  不是部署分佈的校準集。
- 未做：混合精度/down 8bit 的實際 export 驗證、GPTQ/AWQ 類校準
  量化、真機數字。
