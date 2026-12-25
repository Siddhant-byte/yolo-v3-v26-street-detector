# Research Notes: YOLOv3 vs. Ultralytics YOLO26

> Owner: Research & Benchmarking Track  
> Reference: [Ultralytics YOLO26 Documentation](https://docs.ultralytics.com/models/yolo26)

## 1. Transfer Learning Summary
- Pre-trained weights (`yolov3.weights`, `yolo26*.pt`) already learn rich visual features from COCO (80 object classes).
- We reuse these parameters (weights & biases) directly for street-scene detection or fine-tune them on custom street datasets with far less data and compute.

## 2. High-Level Comparison

| Aspect | YOLOv3 (Legacy Darknet) | Ultralytics YOLO26 |
| :--- | :--- | :--- |
| Model files | `yolov3.cfg` + `yolov3.weights` (~242 MB) + `coco.names` | `yolo26n/s/m/l/x.pt` (auto-downloaded) |
| Inference pipeline | Manual post-processing + NMS | Native end-to-end inference, lighter detection head |
| Supported tasks | Object detection | Detection, segmentation, pose, classification, OBB |
| COCO mAP (reported) | Lower than modern YOLO series | 40.9–57.5 mAP across `26n`–`26x` |
| Latency (reported) | Slower on CPU | 1.7–11.8 ms (T4 TensorRT); up to 43% faster CPU ONNX (`26n` vs `11n`) |

## 3. Open Research Questions (To Fill In)
- [ ] How do YOLOv3 and YOLO26 differ on small/distant street objects (traffic lights, pedestrians)?
- [ ] What is the memory & latency tradeoff across `26n`, `26s`, `26m`, `26l`, and `26x` on our laptops?
- [ ] How does confidence threshold affect false positives vs. missed objects?
