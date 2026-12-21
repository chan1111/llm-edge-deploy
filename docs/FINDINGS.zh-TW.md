# 重點

完整的表在 [README](../README.md)。數字以 `results/*.json` 為準。下面只留能拿去講的結論。

x86 的速度是相對值。Phase 5 在 RunPod（threads=8）。Phase 6 的 ExecuTorch 在另一台共享主機（可見約 1.5 core）。這兩組 tok/s 不能排成一張名次。沒有手機，也沒有 NPU latency。

## 1. 量化決定 matmul 進不進 XNNPACK

bf16 的 matmul 沒有被委派。8da4w 之後 linear 被委派，節點覆蓋率大約從 23% 變成 56–62%。

| 模型 | bf16 | 8da4w |
|---|---|---|
| Qwen3-0.6B | 1012/4480 = 22.59% | 2700/4764 = 56.68% |
| MobileLLM-R1-950M | 796/3482 = 22.86% | 2080/3706 = 56.13% |
| MobileLLM-R2-2.5B | 2340/7708 = 30.36% | 4588/7360 = 62.34%，516 subgraphs |

Qwen3 這兩列只代表圖的形狀。那批 ExecuTorch 檔的 RoPE 參數是這個 repo 設錯的，不能當作品質。R2 的 `.pte` 丟掉 embedding norm，覆蓋率不能當成「R2 能部署」。`bench/make_charts.py` 的 FLOPs 覆蓋率是分析值：context 1024 時 R1 93.2%、R2 94.9%，假設剩下的計算是 `custom_sdpa`。

## 2. group size 不能從 Qwen3 抄到 R1

同一套修正後的 Qwen3-0.6B 8da4w（16 題、296 positions、HF fp32；prompt 128 / gen 64）：

| group | 檔案 | top-1 | perplexity Δ | decode |
|---|---|---|---|---|
| 32 | 435,495,936 bytes | 75.0% | +5.4% | 17.5 ms/token |
| 128 | 407,559,168 bytes | 70.6% | +48.8% | 15.7 ms/token |

g32 比 g128 大約多 28 MB，perplexity 損失從 +49% 降到 +5%，decode 只慢約 1.8 ms。

同一套配方在 MobileLLM-R1（16 題、355 positions）：g32 仍是 perplexity +92.6%、top-1 52.7%；g128 是 +296.7%、top-1 38.0%。Phase 7 的 fake-quant 模擬（不是新的 `.pte`）把主因指到 MLP `down_proj`（只量化它是 +40.9%）。混合精度沒有做成 artifact。

## 3. 同一台機器上，手寫 kernel 比 graph delegate 快

Phase 5，Qwen3-0.6B，RunPod x86、threads=8。精度是 8 個 prompt 的 greedy 字面一致，不是上面的 296-position top-1。

| 路線 | 設定 | 大小 | decode |
|---|---|---|---|
| llama.cpp | Q4_0 | 469,087,360 bytes | 49.4 tok/s |
| llama.cpp | Q8_0 | 804,759,680 bytes | 18.2 tok/s |
| llama.cpp | F16 | 1,509,347,712 bytes | 12.4 tok/s |
| LiteRT-LM | dynamic INT8 | 622,100,480 bytes | 9.63 tok/s |
| LiteRT-LM | dynamic INT4 block-32 | 343,670,784 bytes | 9.93 tok/s |

Q4_0 最快，8-prompt 字面一致掉到 2/8。Q8_0 是 6/8。INT4 在這台 host 上幾乎沒有比 INT8 更快，prefill 從 131 tok/s 降到 91。

QNN 是 SM8750 `compile_only`。Qwen3-0.6B 的 16a4w 與 16a8w 各是一個 QnnBackend delegate、外面 0 個 portable op，檔案 692,247,552 bytes。8a8w 拆成 29 個 subgraph、28 個 portable kernel call。沒有 NPU 速度。

## 4. 這些數字不要拿去部署

- Phase 0/1 的 Qwen3 ExecuTorch：`rope_theta` 用了 10000（應為 1,000,000）、`use_hf_rope` 為 false（應為 rotate_half）、`qk_norm_before_rope` 為 false（應為 true）。覆蓋率可用，品質不可用。Phase 0 JSON 寫 `max_seq 2048`，後來的筆記寫 KV cache 128，兩筆對不上。
- R2 的 `.pte`：拿掉 embedding norm 之後，對完整 HF 模型的 top-1 是 6.4%。
- 未改寫的 MobileLLM / MobileMoE ONNX export 失敗。R1 後來的實數 RoPE 圖是 fp32、無 KV cache、只對過一個 13-token prompt。
- `make reproduce` 只會跑 Qwen3-0.6B 的 ONNX export，不會重產這些 JSON。
