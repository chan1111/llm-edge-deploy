# Phase 7: decode 隨 context 跳升定位（Qwen3-0.6B 8da4w g128）

日期：2026-12-18。狀態：定位完成，本地零花費，未 push。
環境：本機 x86（4 vCPU 可見、共享 CPU quota 約 1.5 cores、AMD EPYC 9D25、
L3 32 MiB、RAM ~8GB）、executorch 1.6.0、torch 2.15.0+cpu、matplotlib 3.11.2。
Artifact：`models/phase6_raw/qwen3_0_6b_xnnpack_8da4w_g128.pte`
（407,559,168 B，修好 RoPE params、max_seq 2048 的 Phase 6 版本）。
注意 `models/qwen3_0_6b_xnnpack_8da4w.pte`（406,577,792 B）是修好前的舊
artifact（RoPE 參數錯、KV cache 只有 128），本次沒有用它，也不需要重新 export。

一句話結論：**沒有 kernel 慢路徑門檻；每 token 的實際工作量（process CPU
時間）隨 context 線性成長、由 portable fp32 `custom_sdpa` 讀 KV cache 主導，
Phase 6 的 256→512 四倍跳升是共享主機 quota／鄰居爭用讓有效平行度崩掉、
wall median 被慢速那一群樣本翻過去的假象，不是 cache 尺寸的懸崖。**

## 方法：把「工作」和「等待」分開量

Phase 6 發現 5：decode prompt 128 → 15.7、256 → 20.8、512 → 82.0 ms/token。
嫌疑是 `custom_sdpa` / `update_cache` 在某個 cache 尺寸後走慢路徑
（全 cache copy 或 fallback）。本次用四組互相獨立的量測拆它
（腳本 `bench/decode_context_profile.py`，四種模式都可重跑）：

1. **sweep（交錯固定 start_pos）**：先 prefill 到 1024 一次，之後在
   start_pos = 64/128/192/256/320/384/448/512/768/1024 之間以洗牌順序
   輪流 decode 單 token，12 reps。cache 配置（2048）每個點都相同，
   只有有效 context 長度不同；交錯順序抵銷 load 漂移。每個 token 同時記
   wall 時間與 process CPU 時間（`time.process_time()`，所有 thread 合計）：
   CPU 時間是「做了多少工作」，wall 多出來的部分是「等了多久」。
   爭用只會增加 wall，所以看 min 與 CPU，不看 median 絕對值。
2. **seq（Phase 6 協定重現）**：prefill ctx 後連續 decode 16 token，
   ctx 128/256/512/768，確認跳升在原協定下可重現、且同 run 的 min/CPU
   是否平滑。
3. **etdump（ET profiler）**：`enable_etdump=True` + Inspector 解析，
   ctx 128/256/512/1024 各 5 token（丟掉第 1 個 delegate-init token），
   算 op 群組占比。debug buffer 寫 `outputs/` 不寫 `/tmp`（512MB tmpfs
   會爆，實測踩過）。ETDump 記錄 intermediate 會灌大絕對值，只用占比。
4. **micro（單獨 kernel）**：用 `torch.ops.llama.custom_sdpa` /
   `update_cache` 在 Qwen3 形狀（28 層、16 q heads、8 kv heads、
   head_dim 128、cache [1,2048,8,128] fp32）下單獨量：
   custom_sdpa ×28 = 一個 token 的 attention，update_cache ×56。
   另加 `taskset -c 0` 單核 sweep 當對照。

量測期間主機爭用嚴重（loadavg 1 分鐘值在整個 session 介於 0.2–10，
同時有其他 Phase 7 工作在跑），所以所有 wall median 都是受污染的上界；
結論靠 CPU 時間、wall min、占比與單核對照，不靠絕對數字。

## 結果 1：工作量線性，沒有門檻

sweep（12 reps 交錯）：

| ctx | wall min | wall median | CPU min | CPU median | wall >40ms 比例 |
|---|---|---|---|---|---|
| 64 | 10.7 | 16.7 | 28.0 | 44.3 | 0.33 |
| 128 | 12.1 | 15.9 | 42.1 | 46.3 | 0.17 |
| 192 | 15.8 | 29.7 | 42.9 | 58.4 | 0.42 |
| 256 | 19.3 | 72.9 | 50.8 | 63.0 | 0.83 |
| 320 | 17.9 | 61.9 | 61.5 | 68.4 | 0.58 |
| 384 | 22.4 | 36.5 | 60.7 | 80.1 | 0.42 |
| 448 | 19.3 | 59.0 | 67.7 | 81.9 | 0.50 |
| 512 | 30.6 | 82.5 | 74.0 | 92.9 | 0.83 |
| 768 | 26.6 | 89.8 | 91.1 | 109.8 | 0.83 |
| 1024 | 87.9 | 99.5 | 123.9 | 145.9 | 1.00 |

（ms/token；CPU 為全 thread 合計，含 threadpool spin，所以大於 wall min。）

- CPU median 對 ctx 線性擬合：斜率 0.104 ms/ctx-token、截距 36.6 ms、
  R²=0.989；CPU min 斜率 0.092、R²=0.983。沒有任何一個 ctx 點跳離直線。
- wall 樣本是雙峰的：一群快的（約 11–31 ms，隨 ctx 平滑變大）和一群慢的
  （約 60–115 ms）。ctx 越大，慢的那群比例越高（128 時 17%、512 時 83%、
  1024 時 100%）。**median 在慢群比例跨過 50% 時整段翻到慢群**，看起來
  就是「跳升」；這次 run 翻轉點在 192–256 之間，Phase 6 那次在 256–512
  之間——翻轉點隨主機當下負載移動，本身就證明它不是 cache 尺寸門檻。
- seq 協定同 run 重現 Phase 6 形狀：wall median 15.7（128）→ 50.4（256）
  → 86.6（512）→ 202.2（768），但同批 token 的 wall min 是
  12.9 → 18.9 → 24.7 → 120.4、CPU median 是 47.4 → 49.7 → 80.7 → 102.4，
  工作量平滑、只有等待爆掉。768 的 min 也被污染（該段 loadavg 上升），
  這點如實保留，不挑數據。
- 單核對照（taskset -c 0）：CPU median 25.3 / 35.0 / 55.4 / 94.5 ms
  （ctx 128/256/512/1024），斜率約 0.08 ms/ctx-token、無跳升；
  wall min ≈ CPU min（25.1 @128），證明多核時 wall min 遠小於 CPU 是
  平行度、慢群是平行度被主機收走，不是 kernel 變慢。

## 結果 2：ctx 依賴的工作幾乎全是 custom_sdpa，update_cache 無辜

micro（單獨 kernel，8 reps 交錯）：

| ctx | custom_sdpa ×28 CPU min | CPU median | wall min | update_cache ×56 CPU median |
|---|---|---|---|---|
| 64 | 5.8 | 6.8 | 1.7 | 1.93 |
| 128 | 11.5 | 14.3 | 3.0 | 0.60 |
| 256 | 20.3 | 24.4 | 5.8 | 1.37 |
| 512 | 38.5 | 48.7 | 12.0 | 0.59 |
| 1024 | 82.1 | 93.5 | 28.4 | 0.63 |

- custom_sdpa ×28 的 CPU 對 ctx 斜率 0.078–0.089 ms/ctx-token
  （min/median 擬合，R²=0.997–0.999），與整模型 CPU 斜率 0.092–0.104
  同量級：**ctx 依賴的工作有八到九成就是 sdpa 本身**，且嚴格線性、
  無 fallback 門檻（fallback 會在 CPU 曲線上留下折點，沒有）。
- update_cache ×56 全部 ctx 都約 0.5–1.9 ms（噪音範圍內平坦），
  不是 O(n) copy、更不是 O(n²)：它每 token 只寫 1 個位置的 K/V，
  量測與預期一致。全 cache copy 假設被直接否證。

ETDump 占比（每 token 占比的中位數，丟第 1 token；絕對值被 logging 灌大，
只看占比）：

| ctx | custom_sdpa | XNNPACK delegate | update_cache | 其他 |
|---|---|---|---|---|
| 128 | 17.6% | 80.8% | 0.1% | 0.8% |
| 256 | 51.0% | 44.8% | 0.1% | 2.0% |
| 512 | 66.3% | 18.5% | 0.1% | 0.6% |
| 1024 | 78.0% | 21.3% | 0.0% | 0.3% |

占比隨 ctx 平滑此消彼長（512 那列合計約 86%，缺口是 embedding 等
事件在 dump 裡的 collation 不完整，圖表有重新正規化並註明）。
delegate 的絕對工作不隨 ctx 變，sdpa 線性長大，所以占比自然交叉，
交叉點約在 ctx 256 附近——這是「誰主導」的交叉，不是慢路徑切換。

## 為什麼 sdpa 這麼貴：fp32 KV cache 的讀取量

custom_sdpa 在 portable 路徑上、KV cache 是 fp32。每 decode 一個 token，
sdpa 要讀全部歷史 K/V：28 層 × 2（K+V）× ctx × 8 heads × 128 dim × 4 B
= ctx 512 時 **117 MB/token**、1024 時 235 MB/token（ctx 128 時 29 MB，
約等於 L3 32 MiB）。對照 sdpa FLOPs 只有 4·dim·ctx·layers
= 59 MFLOP/token @512——這是記憶體頻寬問題，不是算力問題：
117 MB 用 CPU 時間斜率換算約 1.5–3 GB/s 的有效讀取率（portable kernel
沒有把頻寬吃滿），但量級上 KV 讀取在 ctx 512 已與 4bit 權重串流
（約 350 MB/token）同級。真正的優化方向是 KV 量化（int8 KV 直接砍半
以上讀取量）、讓 sdpa 進 delegate、或 flash 式分塊，而不是找門檻。

## 假設裁決

| 假設 | 裁決 | 關鍵證據 |
|---|---|---|
| update_cache 全 cache copy O(n)/O(n²) | 否證 | micro ×56 平坦 0.5–1.9 ms；ETDump 占比 0.1% |
| custom_sdpa 某尺寸後 fallback 慢路徑 | 否證 | CPU 曲線線性 R²≥0.98（整模型）/0.997（micro），無折點；占比平滑成長 |
| threadpool 本身在某 ctx 序列化 | 否證（為主因） | 單核 CPU 斜率與多核相同；wall min 在 ctx 512 仍 30.6 ms（平行度還在） |
| 記憶體頻寬門檻（L3 溢出）造成懸崖 | 否證（為懸崖） | KV 讀取量線性、CPU 線性；L3 溢出只貢獻斜率，不產生跳升 |
| 共享主機 quota／鄰居爭用收走平行度 | **成立** | wall 雙峰、慢群比例隨 ctx 上升、median 翻轉點隨負載移動（本次 192–256、Phase 6 256–512）、CPU 時間全程線性 |

證據等級：「沒有 kernel 門檻」是強證據（四組量測互相獨立、結論一致）；
「quota 與鄰居爭用各占多少」是中證據——cell 內讀不到 cgroup cpu.max、
steal time 在探針 run 裡很小，兩者在本機無法完全分開，但兩者都是主機
排程、都不是 artifact 的性質，對結論沒有差別。

## 誠實邊界

- 本機是共享主機，wall 絕對值（尤其 median 與 ctx 1024 的 min）受污染，
  不是手機數字、也不是這台機器獨占時的數字；能主張的是斜率、占比、
  雙峰結構與翻轉點移動。
- sweep 的固定 start_pos 會重複寫同一個 cache 位置（數值不正確、
  時序等價：dense op 時序與數值無關）；seq 協定是正確性對照，兩者
  CPU 斜率一致。
- micro 用 eager `torch.ops` 的同族 kernel、形狀相同，但 dispatch 路徑
  與 ET runtime 不同；它證明的是 kernel 工作量形狀，不是 runtime 絕對值。
- ETDump 絕對值被 intermediate logging 灌大（每 token wall 從約 15 ms
  變 80–300 ms），占比也受爭用影響；只用來確認「誰隨 ctx 長大」。
- 真機（arm64/NPU、獨占核心）預期 decode 隨 ctx 近線性變慢、斜率由
  KV 讀取頻寬決定，不預期有懸崖；但這是推論，未量測。

## 產出

- `results/phase7-decode-context.json`：全部原始量測（sweep/seq/micro/
  單核/etdump）+ 擬合與 KV 讀取量分析；schema 沿 Phase 6
  （validator 標 aggregate 警告、0 errors，與 Phase 6 檔案同級）。
- `docs/assets/phase7_decode_context.{svg,png}`：wall min/median、
  CPU median、Phase 6 點對 ctx 曲線。
- `docs/assets/phase7_decode_op_share.{svg,png}`：ETDump op 占比堆疊圖
  （重新正規化到 100%）。
- `bench/decode_context_profile.py`：四模式 profiling 腳本，可重跑。
- `bench/make_phase7_decode_charts.py`：圖表生成（數字全讀 JSON；
  與另一工作線的 `bench/make_phase7_charts.py` 分開，避免衝突）。
- 原始輸出在 `outputs/phase7_decode/`（含 assemble.py）。
