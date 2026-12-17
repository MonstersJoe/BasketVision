"""
把 OpenHoopVision 的球场关键点模型（MobileNetV4-Conv-Small，896x512，33 点）
导出成 ONNX，供 C++ / cv::dnn 使用。

用法：python export_court_onnx.py
输出：court_keypoints.onnx
"""
import sys, types, os, importlib.util
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.join(HERE, "court_mobilenetv4_896x512.pt")
OUT  = os.path.join(HERE, "court_keypoints.onnx")
SRC  = os.path.join(HERE, "court.py")

# --- 1) 给 court.py 的两个外部依赖打桩 -------------------------------------
# 它 import 了 models.inference.CudaInferenceExecutor 和 tracking.court.COURT_KEYPOINT_COUNT，
# 我们只需要模型结构本身。
KP_COUNT = 33

models_mod = types.ModuleType("models")
infer_mod  = types.ModuleType("models.inference")
class CudaInferenceExecutor:          # 只是占位，不会被用到
    def __init__(self, *a, **k): pass
    def submit(self, *a, **k): raise RuntimeError("stub")
infer_mod.CudaInferenceExecutor = CudaInferenceExecutor
models_mod.inference = infer_mod

tracking_mod = types.ModuleType("tracking")
court_mod    = types.ModuleType("tracking.court")
court_mod.COURT_KEYPOINT_COUNT = KP_COUNT
tracking_mod.court = court_mod

sys.modules["models"]          = models_mod
sys.modules["models.inference"] = infer_mod
sys.modules["tracking"]        = tracking_mod
sys.modules["tracking.court"]  = court_mod

# --- 2) 载入 court.py -------------------------------------------------------
spec = importlib.util.spec_from_file_location("ohv_court", SRC)
mod  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

print("module loaded:", [n for n in dir(mod) if n.startswith("_Court") or n.startswith("_Mobile")])

# --- 3) 读 checkpoint -------------------------------------------------------
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
print("checkpoint keys:", list(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt))
backbone = ckpt.get("backbone")
w, h = ckpt.get("width"), ckpt.get("height")
print(f"backbone={backbone}  input={w}x{h}  state_dict entries={len(ckpt['model'])}")

# --- 4) 构建并加载 ---------------------------------------------------------
model = mod._CourtHeatmapModel(backbone)
missing, unexpected = model.load_state_dict(ckpt["model"], strict=True), None
model.eval()
print("state_dict loaded strictly")

# --- 5) 导出 ONNX -----------------------------------------------------------
dummy = torch.zeros(1, 3, 512, 896, dtype=torch.float32)
with torch.no_grad():
    hm, vis = model(dummy)
print(f"torch forward ok: heatmaps={tuple(hm.shape)}  visibility={tuple(vis.shape)}")

torch.onnx.export(
    model,
    dummy,
    OUT,
    input_names=["input"],
    output_names=["heatmaps", "visibility"],
    opset_version=13,
    do_constant_folding=True,
    dynamo=False,
)
print("exported ->", OUT, os.path.getsize(OUT), "bytes")

# --- 6) 自检：ONNX 与 PyTorch 输出是否一致 ----------------------------------
try:
    import onnxruntime as ort
    sess = ort.InferenceSession(OUT, providers=["CPUExecutionProvider"])
    import numpy as np
    ref_hm, ref_vis = sess.run(None, {"input": dummy.numpy()})
    with torch.no_grad():
        th_hm, th_vis = model(dummy)
    d1 = float(np.abs(ref_hm - th_hm.numpy()).max())
    d2 = float(np.abs(ref_vis - th_vis.numpy()).max())
    print(f"onnxruntime check: max|dH|={d1:.3e}  max|dV|={d2:.3e}")
except ImportError:
    print("onnxruntime not installed, skipping numeric check")

# --- 7) 用 OpenCV DNN 再验一次（和 C++ 侧同一个后端）------------------------
try:
    import cv2
    net = cv2.dnn.readNetFromONNX(OUT)
    blob = cv2.dnn.blobFromImage(dummy.numpy())  # 已经是 NCHW float，直接透传
    net.setInput(dummy.numpy())
    outs = net.forward(net.getUnconnectedOutLayersNames())
    print("cv2.dnn outputs:", [o.shape for o in outs])
except Exception as e:
    print("cv2.dnn check failed:", e)
