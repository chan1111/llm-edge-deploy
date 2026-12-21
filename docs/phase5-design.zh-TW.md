> **更正（2026-12-21）**：這是實驗前的設計，實驗已經跑完；正文保留當時的計畫。執行紀錄在 `docs/experiments/phase5-litert-qnn.md`（A+C 已跑，其後擴大模型與量化矩陣並加入 llama.cpp，未做 D 臂）。第 6 節的待決事項是當時的問句。Qwen3-0.6B 的 ExecuTorch XNNPACK latency 與精度已由 Phase 6 在 x86 量測（相對數字、爭用主機，不是手機數字）；`llama::custom_sdpa` 與 `update_cache` 在 executorch 1.6.0 wheel 內。QNN 仍是 SM8750 compile_only，沒有 NPU latency。後續更正見 `README.md` 與 `docs/ERRATA.md`。

# Phase 5 設計：LiteRT-LM 與 QNN 兩臂

狀態：實驗前設計稿，可行性已查（2026-12-17）。實驗已執行，正文保留當時的計畫。
日期：2026-12-17
前置：Phase 0–4 已完成（ExecuTorch XNNPACK vs ONNX，Qwen3 control +
Mobile 家族）。撰寫當時的已知缺口：latency 與量化精度損失未量測。

## 1. 這一 phase 要回答什麼

Phase 0–4 比的是「同一模型、兩條 export 路線的 partition 覆蓋率」。
Phase 5 把問題推進一層：**換成手機廠實際在用的 NPU 路線，
partition、量化、體積、速度的取捨長什麼樣？**

1. LiteRT-LM（Google，Android 正規路徑）對同一個 Qwen3-0.6B control，
   export 難易度、量化方案、artifact 體積、host CPU 速度如何？
2. ExecuTorch QNN backend（Hexagon NPU）對同一模型，
   partition 覆蓋率與 context binary 佈局如何？跟 XNNPACK 的
   56.7%（8da4w）比，NPU delegate 吃掉多少、剩下什麼？
3. 同一個模型要上 Qualcomm NPU，現在有兩條編譯路徑
   （ExecuTorch QNN partitioner vs LiteRT NPU AOT），
   產物與限制差在哪？
4. Mobile 家族（自訂架構、MoE）進這兩條路線會卡在哪？
   （預期：卡在架構支援清單，跟 ONNX 全滅同等級的發現，照實記錄。）

不回答的：真機 NPU latency。手邊沒有 Snapdragon 裝置，
不宣稱任何未實測的 NPU 效能數字（延續 DESIGN.zh-TW.md 第 4 節原則）。

## 2. 可行性查證結果（2026-12-17）

### 2.1 LiteRT-LM：可行，成本低

- 官方轉換工具 `litert-torch export_hf` 直接吃 Hugging Face checkpoint，
  輸出 `.litertlm`；支援架構清單含 Qwen 3、Gemma 4、Llama、Mistral、
  SmolLM 3。預設量化 `dynamic_wi8_afp32`（per-channel INT8 權重、
  FP32 activation），可用 `--quantization_recipe` 換 INT4 等 recipe。
  來源：https://developers.google.com/edge/litert/conversion/pytorch/genai
- 對照組有現成 artifact 可當 sanity reference：
  `litert-community/Qwen3-0.6B` 有 dynamic INT4（block-32，328 MiB）與
  dynamic INT8（586 MB）兩版，context 4096；另有 MediaTek MT6993
  a16w8 NPU 版（992 MB）。注意版本耦合：INT4 版 GPU path 需要
  LiteRT-LM ≥ 0.19.0。
  來源：https://huggingface.co/litert-community/Qwen3-0.6B
- Runtime 有 pip 版（查證時最新 `litert-lm 0.20.1`），含
  `litert-lm benchmark` CLI，輸出 prefill / decode tok/s 與 TTFT。
  本機 Linux x86 可跑 CPU backend；GPU backend 在桌面走 WebGPU，
  NPU 需要 Android 真機或 AOT 編譯產物。
- NPU AOT：`export_hf` 支援 `--aot_backend=qualcomm`
  （例：`--aot_soc_model=SM8750`）與 `--aot_backend=mediatek`，
  需另裝 NPU SDK extensions（`ai-edge-litert[npu-sdk]`）。
  這讓「LiteRT 編到 Qualcomm NPU」成為可選的第三臂，
  與 ExecuTorch QNN 正面對照。
- Mobile 家族預期卡點：export_hf 只驗證清單內的 `model_type`，
  MobileLLM 自訂架構不在清單；MoE 在 LiteRT 轉換 cookbook 明確標為
  blocked（custom moe kernel 只支援 GELU、generic lowering 產生
  未註冊的 sort op）。用 LiteRT Torch Generative API 的 building
  blocks 重寫模型是另一個量級的工程，Phase 5 不做，只記錄分類結果。
  來源：https://disks.eu.org/google-ai-edge/litert-samples/blob/main/models/conversion.md

### 2.2 QNN（ExecuTorch backend）：可行，半天時間盒

- 正確入口是 `examples/qualcomm/oss_scripts/llama/llama.py`
  （`examples/models/llama/` 的 QNN 路徑已過時、產物錯誤）。
  已註冊的 decoder model 含 `qwen3-0_6b` 與 `qwen3-1_7b`，
  與本專案 control 完全對齊。`--model_mode hybrid` 是
  prefill（ar_len 128）+ decode 雙 graph；`--compile_only`
  只在 host 上 export + 量化 + 編譯 `.pte`，不需要真機。
  來源：https://github.daili001.workers.dev/zingo/executorch/blob/main/.wiki/backends/qnn/overview.md
- 量化方案：QnnQuantizer 支援 8a8w（預設）、16a16w、16a8w、
  16a4w、16a4w_block；LLM recipe 常用 16a4w_block + KV cache 8-bit
  + LM head 16a8w 的混合精度，並可 sharding 切分模型。
  校準資料用 wikitext（recipe 預設少量 sample）。
  來源：https://docs.pytorch.org/executorch/1.1/_sources/backends-qualcomm.md.txt
- 工具鏈：QAIRT（QNN）SDK 可直接下載（文件推薦 2.51.0），
  host 驗證環境 Ubuntu 22.04 x64；需要 `QNN_SDK_ROOT`、
  Android NDK（build runner 時）、ExecuTorch source build。
  Context binary 綁單一 SoC（SM8650 = 8 Gen 3 / HTP v75，
  SM8750 = 8 Elite / HTP v79），換晶片要重編。
  來源：https://docs.pytorch.org/executorch/main/_sources/backends-qualcomm.md.txt
- 主機資源：官方 Llama 3B QNN export 要求 host >64GB RAM、
  耗時數小時。Qwen3-0.6B 小得多，但本機 VM 只有 7GB RAM / 4 核，
  export 放 RunPod CPU pod 跑，預算見第 6 節。
- 社群已有同模型同路徑的公開 artifact 可交叉核對產物大小
  （例：Qwen3-0.6B QNN SM8750 hybrid 2k context 約 0.70 GB），
  只作 sanity check，不引用其效能數字。
  來源：https://huggingface.co/experimentalmachines/Qwen3-0.6B-ExecuTorch

### 2.3 Qualcomm AI Hub / Genie：不做主臂，只作參考

- AI Hub 的 LLM 路線（qai-hub-models → Genie bundle）只支援
  catalog 內手寫適配過的架構（如 Qwen3-4B、Llama 3.2），
  任意 HF 模型不能直接轉；Qwen3-0.6B control 不在 catalog，
  換模型就失去與 Phase 0–4 的可比性。
- Genie bundle 要在 Snapdragon 真機上跑；AI Hub hosted device
  profile 只對 catalog 模型開放，且需要 Qualcomm 帳號 + API token。
- 結論：Phase 5 不開 AI Hub 臂。README 引用其公開 profile 時
  明確標示「Qualcomm 公布數字，非本專案實測」。
  來源：https://github.com/qualcomm/ai-hub-apps/tree/main/tutorials/llm_on_genie

## 3. 實驗矩陣

模型：Qwen3-0.6B 為主（與 Phase 0/1 同一 control，數字可直接接續）。
Qwen3-1.7B 為選配（兩臂都有 recipe，時間允許才跑）。
Mobile 家族只做架構分類記錄，不嘗試轉換。

| 臂 | 路線 | 量化 | 產物 | 能量什麼 |
|---|---|---|---|---|
| A | LiteRT-LM 自行 export_hf | INT8 預設 + INT4 recipe | .litertlm | 體積、host CPU TTFT/decode、精度 |
| B | LiteRT-LM 官方預轉 artifact | INT4 / INT8 | .litertlm | sanity reference（非自製，標示） |
| C | ExecuTorch QNN compile_only（SM8750） | recipe 預設（16a4w_block 類） | .pte + context binary | partition 覆蓋率、子圖數、體積 |
| D | LiteRT NPU AOT qualcomm SM8750（選配） | 依 NPU recipe | .litertlm（AOT） | 與 C 同模型同 SoC 的編譯路徑對照 |
| 基準 | Phase 0/1 既有：ET XNNPACK 8da4w、ONNX int8 | — | .pte / .onnx | 既有數字接續比較 |

統一量測（每臂都記，量不到的寫「未量測」及原因）：

- Artifact 體積（MB）與 context 長度設定
- Partition 覆蓋率：op 數占比 + 估計 FLOPs 占比（沿用 Phase 0–4 定義；
  跨 stack 定義不同，表格註明不可直接排名）
- 子圖 / context binary 數量與切分方式（prefill/decode 分離、sharding）
- 掉回 CPU 的 op 清單與原因分類
- 精度：固定 prompt 集 greedy 生成，top-1 match 與輸出一致性，
  對照 HF bf16 參考；條件允許加 wikitext 小切片 perplexity
- 速度（僅可執行臂）：TTFT、prefill tok/s、decode tok/s、peak RSS，
  明確標示 host 規格，不外推到手機
- Export 成本：耗時、host RAM 峰值、失敗與 workaround

混淆變因控制：

- Qwen3 thinking mode 會污染生成長度與速度比較：固定關閉 thinking
  （或固定 template），四臂一致。
- 版本鎖定：litert-lm、litert-torch、executorch、QAIRT SDK 版本
  全部記錄；LiteRT-LM 仍 <1.0，API 與 artifact 相容性以實測為準。
- Context 長度統一 2048（QNN hybrid 與 LiteRT 預轉版 4096 不同，
  自行 export 時對齊，預轉版只作參考不進主表）。

## 4. 步驟與停損（每步可獨立停）

1. **5A LiteRT-LM（約半天）**：pip 裝 litert-lm + litert-torch，
   export_hf 轉 Qwen3-0.6B INT8/INT4，benchmark CLI 跑 host CPU，
   精度對照。卡住超過 2 小時記錄卡點，先跳 5B。
2. **5B QNN compile_only（半天時間盒，沿用原設計）**：下載 QAIRT SDK，
   ExecuTorch source build，`llama.py --decoder_model qwen3-0_6b
   --soc_model SM8750 --model_mode hybrid --compile_only`，
   拆 partition 報告。時間盒到未通，記錄卡點即結案，不無限 debug。
3. **5C 合成（約 2 小時）**：四臂對照表、實驗紀錄
   （思考/過程/結果/分析，沿用既有格式）、README 結論表更新、
   一句可 defend 的結論。選配 D 臂（LiteRT NPU AOT）在 5A/5B
   都順利且 Chan 同意時才加。

## 5. 風險與誠實邊界

- 沒有真機 → QNN 臂只有 partition 與體積，沒有 latency；
  LiteRT 速度是 x86 host CPU 數字，不是手機數字。兩者都不外推。
- LiteRT-LM 版本迭代快且 <1.0，artifact 與 runtime 版本耦合
  （已知 INT4 GPU path 需 ≥0.19）；鎖版本、記錄版本。
- QNN context binary 綁 SoC 與 QAIRT 版本，產物不可攜；
  這本身是與 XNNPACK/LiteRT 可攜性的重要對照點，寫進分析。
- QAIRT SDK 有其授權條款：SDK 與 context binary 不進 repo，
  只記錄版本與取得方式（比照 Mobile 權重處理）。
- 校準資料（wikitext）影響 QNN 量化精度，精度數字註明校準條件，
  不與無校準的 weight-only 量化直接排名。

## 6. 預算與待決事項

- 預算：export 放 RunPod CPU pod（本機 7GB RAM 不足），
  建議上限 US$3，跑完關機回報實際花費。LiteRT 臂本機可跑，
  不需 GPU。
- 待 Chan 決定：
  1. QNN target SoC：SM8750（8 Elite，較新）或 SM8650（8 Gen 3，
     文件範例多）？建議 SM8750，LiteRT AOT 範例亦用 SM8750，
     D 臂對照最乾淨。
  2. RunPod 上限 US$3 是否同意。
  3. 是否加 D 臂（LiteRT NPU AOT），或先跑 A+C 看結果再說。
