"""Export Qwen3 (HF) to ONNX, no KV cache, fixed seq len for partition analysis.

Usage: python export/onnx/export_qwen3.py Qwen/Qwen3-0.6B models/qwen3_0_6b.onnx
"""
import sys, os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch
from transformers import AutoModelForCausalLM

model_id, out = sys.argv[1], sys.argv[2]
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
model.eval()

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, input_ids):
        return self.m(input_ids=input_ids, use_cache=False).logits

dummy = torch.randint(0, 1000, (1, 16))
torch.onnx.export(Wrap(model), dummy, out, input_names=["input_ids"],
                  output_names=["logits"], opset_version=18,
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                "logits": {0: "batch", 1: "seq"}})
print("saved", out, os.path.getsize(out))
