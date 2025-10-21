from ultralytics import YOLO
from PIL import Image
from io import BytesIO
import os
import time  # ✅ For latency tracking

from app import monitor  # ✅ Observability added

# 🔒 Patch PyTorch safe unpickling with all required globals
# from torch.serialization import add_safe_globals
# from torch.nn import (
#     Module, Sequential, ModuleList, Conv2d, BatchNorm2d, MaxPool2d,
#     ReLU, LeakyReLU, SiLU, Upsample
# )
# from ultralytics.nn.modules.conv import Conv, DWConv, Concat
# from ultralytics.nn.modules.block import (
#     C2f, Bottleneck, SPPF, BottleneckCSP, C3, C3x, C3TR, C2, DFL  # ✅ Added DFL
# )
# from ultralytics.nn.modules.head import Detect  # ✅ Needed for head parsing
# from ultralytics.nn.tasks import DetectionModel

# 📦 Add all necessary safe globals
# add_safe_globals([
#     Module,
#     Sequential,
#     ModuleList,
#     Conv2d,
#     BatchNorm2d,
#     MaxPool2d,
#     ReLU,
#     LeakyReLU,
#     SiLU,
#     Upsample,
#     Conv,
#     DWConv,
#     Concat,
#     DetectionModel,
#     C2,
#     C2f,
#     C3,
#     C3x,
#     C3TR,
#     Bottleneck,
#     BottleneckCSP,
#     SPPF,
#     Detect,  # ✅ Fix for `head.Detect`
#     DFL       # ✅ Final fix for `block.DFL`
# ])

# ✅ Load YOLOv8 model once
model_path = os.path.join(os.path.dirname(__file__), 'yolo', 'models', 'best.pt')
model = YOLO(model_path)

# ✅ Warmup the model once to avoid first-time high latency
try:
    dummy = Image.new('RGB', (640, 640), color='white')  # Neutral dummy input
    _ = model(dummy)
except Exception as e:
    print(f"⚠️ Model warmup failed: {e}")

def run_inference(image_bytes):
    start_time = time.perf_counter()  # ✅ Start latency timer outside try

    try:
        img = Image.open(BytesIO(image_bytes)).convert("RGB")
        results = model(img)
        result = results[0]

        detections = []
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].tolist()

            detections.append({
                'class_id': cls,
                'class_name': model.names[cls],
                'confidence': conf,
                'bbox': xyxy
            })

        class_names = [d['class_name'] for d in detections]
        monitor.record_inference(class_names)  #  Only called here if no exception occurred

        latency = time.perf_counter() - start_time  # End timer
        monitor.record_latency('run_inference', latency)         #  Task latency
        monitor.record_model_latency(latency)                    #  Inference latency source

        return detections

    except Exception as e:
        print(f"❌ Error running inference: {e}")
        monitor.record_inference([])  #  Only truly failed inference is recorded here

        latency = time.perf_counter() - start_time  # ✅ Still record actual latency duration
        monitor.record_latency('run_inference', latency)        #  Task latency
        monitor.record_model_latency(latency)                   #  Inference latency even on error

        return []
