"""
YOLO crop + LVEF predict pipeline utilities.
All paths come from config dict -- nothing hardcoded.
"""

import os, sys, re
import numpy as np
import torch


def load_yolo(cfg):
    """Load YOLOv9 model from paths in cfg."""
    yolov9_path = cfg["yolov9_path"]
    weights = cfg["yolo_weights"]
    img_size = cfg["yolo_img_size"]

    sys.path.insert(0, yolov9_path)
    orig = os.getcwd()
    os.chdir(yolov9_path)
    from models.common import DetectMultiBackend
    from utils.general import check_img_size
    from utils.torch_utils import select_device
    os.chdir(orig)

    device = select_device("0" if torch.cuda.is_available() else "cpu")
    os.chdir(yolov9_path)
    model = DetectMultiBackend(weights, device)
    os.chdir(orig)
    stride = int(model.stride)
    imgsz = check_img_size(img_size, s=stride)
    model.eval()
    return model, stride, imgsz, device


def yolo_crop_single(img_bgr, model, stride, imgsz, device, cfg):
    """Run YOLO on a single BGR image, return the ECG crop or None."""
    yolov9_path = cfg["yolov9_path"]
    conf_thres = cfg["yolo_conf_thres"]
    iou_thres = cfg["yolo_iou_thres"]
    ecg_label = cfg["ecg_layout_label"]

    sys.path.insert(0, yolov9_path)
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression, scale_boxes

    lb = letterbox(img_bgr, imgsz, stride=stride, auto=True)[0]
    lb = lb.transpose((2, 0, 1))[::-1]
    lb = np.ascontiguousarray(lb)
    t = torch.from_numpy(lb).to(device).float() / 255.0
    if t.ndimension() == 3:
        t = t.unsqueeze(0)

    with torch.no_grad():
        pred = model(t)[0]
        pred = non_max_suppression(pred, conf_thres, iou_thres)

    det = pred[0]
    if det is None or len(det) == 0:
        return None

    det[:, :4] = scale_boxes(t.shape[2:], det[:, :4], img_bgr.shape).round()
    h, w = img_bgr.shape[:2]
    layout, every = [], []
    for *xyxy, conf, cls in det:
        x1, y1, x2, y2 = [max(0, int(v)) for v in xyxy]
        x2, y2 = min(w, x2), min(h, y2)
        every.append((x1, y1, x2, y2))
        if int(cls) == ecg_label:
            layout.append((x1, y1, x2, y2))

    boxes = np.array(layout if layout else every)
    if boxes.size == 0:
        return None
    crop = img_bgr[boxes[:, 1].min():boxes[:, 3].max(),
                    boxes[:, 0].min():boxes[:, 2].max()]
    return crop if crop.size > 0 else None


def batch_crop(image_dir, crop_dir, cfg, progress_callback=None):
    """Crop all images in image_dir, save to crop_dir. Returns (n_cropped, n_failed)."""
    import cv2
    os.makedirs(crop_dir, exist_ok=True)
    model, stride, imgsz, device = load_yolo(cfg)

    files = sorted(f for f in os.listdir(image_dir)
                   if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    already = set(os.listdir(crop_dir))
    todo = [f for f in files if f not in already]

    n_failed = 0
    for i, fname in enumerate(todo):
        img = cv2.imread(os.path.join(image_dir, fname))
        if img is None:
            n_failed += 1
            continue
        crop = yolo_crop_single(img, model, stride, imgsz, device, cfg)
        if crop is None:
            n_failed += 1
            continue
        cv2.imwrite(os.path.join(crop_dir, fname), crop)
        if progress_callback and ((i + 1) % 50 == 0 or i == len(todo) - 1):
            progress_callback(i + 1, len(todo), n_failed)

    return len(todo) - n_failed, n_failed


def build_csv(crop_dir, gt_map, sid_pattern, out_csv):
    """Build a predict-ready CSV from cropped images + ground truth map."""
    import pandas as pd
    crops = sorted(os.listdir(crop_dir))
    rows = []
    for fname in crops:
        m = re.match(sid_pattern, fname)
        if not m:
            continue
        sid = int(m.group(1))
        if sid not in gt_map:
            continue
        rows.append({
            "NFER_PID": sid, "NFER_DTM": sid,
            "IMAGE_PATH": os.path.join(crop_dir, fname),
            "LABEL.1": gt_map[sid],
            "NFER_AGE": 50, "GENDER": "M",
        })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df
