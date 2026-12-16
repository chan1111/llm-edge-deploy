# Concepts: graph partitioning for on-device deployment

## The core idea

On a phone there is no CUDA graph capture. Instead, the graph is compiled
ahead of time and split: subgraphs an accelerator (NPU/GPU) can run are
delegated to it; the rest stays on CPU. Submitting a whole delegated
subgraph at once is the on-device analogue of graph capture — launch
overhead is paid once per subgraph, not per op.

## ExecuTorch

- PyTorch-only. At export time (on a workstation), `torch.export` captures
  a static graph; a **partitioner** per backend (XNNPACK, QNN, Core ML, ...)
  claims the contiguous subgraphs it supports; each claimed subgraph is
  compiled to the backend's format and embedded in a `.pte` file.
- Memory planning happens at compile time; the on-device runtime is tiny.
- Quantization via torchao at module level (e.g. INT4 groupwise weights +
  INT8 dynamic activations for LLMs).

## ONNX / ONNX Runtime

- Framework-neutral exchange format. Traditionally, **Execution Providers**
  claim subgraphs at load time on the device; the full runtime ships with
  the app. Offline compilation (EPContext) moves this toward compile time.
- Quantization via QDQ nodes inserted at graph level.

## Shared pitfalls (what the experiments measure)

- **Fragmentation**: many small delegated subgraphs means CPU<->NPU data
  movement eats the speedup. Fewer, larger subgraphs win.
- **Quantization format lock-in**: each backend wants its own format, so
  the same model is exported (and calibrated) once per target chip.
- **Non-standard ops** fall back to CPU and become the bottleneck unless a
  custom op is written for that backend.
- **Coverage is not speed**: 95% of ops delegated can still be slow if the
  remaining 5% sits on the critical path or forces layout conversions.

## Server vs. device (vLLM contrast)

vLLM serves many users on one big GPU: continuous batching, PagedAttention,
throughput-bound. On-device is one user, batch=1, bounded by power,
thermals, memory footprint, and model file size. Architecture understanding
transfers; the optimization target does not.
