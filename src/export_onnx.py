import argparse, os, torch, numpy as np
from adapter import Model

class Wrap(torch.nn.Module):
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, content, style): return self.m.stylize(content, style).clamp(0, 1)

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="third_party/MicroAST")
ap.add_argument("--models", default="out/models")
ap.add_argument("--out", default="out/MicroAST-Plus.onnx")
a = ap.parse_args()
m = Model(a.repo, a.models).eval()
w = Wrap(m).eval()
c, s = torch.rand(1, 3, 256, 256), torch.rand(1, 3, 256, 256)
dyn = {"content": {0: "b", 2: "h", 3: "w"}, "style": {0: "b", 2: "sh", 3: "sw"}, "output": {0: "b", 2: "h", 3: "w"}}
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
import inspect
extra = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
torch.onnx.export(w, (c, s), a.out, input_names=["content", "style"], output_names=["output"],
                  dynamic_axes=dyn, opset_version=17, do_constant_folding=True, **extra)
import onnxruntime as ort
sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
c2, s2 = torch.rand(1, 3, 320, 384), torch.rand(1, 3, 288, 256)
o = sess.run(None, {"content": c2.numpy(), "style": s2.numpy()})[0]
with torch.no_grad(): ref = w(c2, s2).numpy()
diff = float(np.abs(o - ref).max())
assert diff < 1e-2, f"ONNX lệch PyTorch: {diff}"
print("ONNX OK", o.shape, "max|diff| =", float(np.abs(o - ref).max()), "size MB =", os.path.getsize(a.out) / 1e6)
