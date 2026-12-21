"""Phase 0/1 measurements: ONNX EP assignment + latency, ET pte latency.

Fixed prompt token ids, greedy single-step forwards (no KV cache for ONNX
export; ET pte has KV cache, called with start_pos). Conditions recorded
in output JSON.
"""
import json, os, sys, time, collections
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np

PROMPT = [9707, 25, 220, 17, 220, 16, 13]  # placeholder ids, fixed length 7... replaced below

def bench_onnx(path):
    import onnx, onnxruntime as ort
    m = onnx.load(path, load_external_data=False)
    ops = collections.Counter(n.op_type for n in m.graph.node)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    ids = np.array([[151644, 872, 198, 9707, 25, 220, 17]], dtype=np.int64)
    times, top1 = [], None
    for i in range(6):
        t = time.perf_counter()
        out = sess.run(None, {"input_ids": ids})[0]
        times.append(time.perf_counter() - t)
        top1 = int(out[0, -1].argmax())
    return {"nodes": sum(ops.values()), "op_types": dict(ops.most_common()),
            "providers": sess.get_providers(),
            "forward_s_median_warm": sorted(times[1:])[len(times[1:])//2],
            "forward_s_all": times, "top1_next": top1,
            "file_bytes": os.path.getsize(path) + (os.path.getsize(path + ".data") if os.path.exists(path + ".data") else 0)}

def bench_et(path):
    import torch
    # These imports register llama::custom_sdpa / update_cache. The ops
    # ship in the executorch 1.6.0 wheel; skipping the import makes
    # load_method fail and looks like a missing kernel.
    from executorch.extension.llm.custom_ops import custom_ops  # noqa: F401
    from executorch.kernels import quantized  # noqa: F401
    from executorch.runtime import Runtime
    rt = Runtime.get()
    prog = rt.load_program(path)
    method = prog.load_method("forward")
    ids = torch.tensor([[151644, 872, 198, 9707, 25, 220, 17]], dtype=torch.long)
    times, top1 = [], None
    for i in range(4):
        t = time.perf_counter()
        out = method.execute([ids, torch.tensor([0])])
        times.append(time.perf_counter() - t)
        logits = out[0]
        top1 = int(logits[0, -1].argmax()) if logits.dim() == 3 else int(logits.argmax())
    return {"forward_s_all": times, "top1_next": top1,
            "file_bytes": os.path.getsize(path)}

if __name__ == "__main__":
    kind, path = sys.argv[1], sys.argv[2]
    fn = bench_onnx if kind == "onnx" else bench_et
    print(json.dumps(fn(path), indent=2))
