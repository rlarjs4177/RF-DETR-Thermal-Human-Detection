# -*- coding: utf-8 -*-
"""
evaluate_clean.py

- IoU >= 0.5
- PASCAL VOC 2007 protocol 기반 (mAP@0.5)
- 출력: TP / FP / FN / Precision / Recall / F1 / mAP@0.5
---------------------------------
"""

import os
import json
import numpy as np
from glob import glob


# -----------------------------
# IoU 계산
# -----------------------------
def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


# -----------------------------
# 예측 JSON 로드 
# -----------------------------
def load_preds(pred_dir, score_thresh=0.0):
    records = []

    for pf in glob(os.path.join(pred_dir, "*.json")):
        with open(pf, "r", encoding="utf-8") as f:
            preds_json = json.load(f)

        # 예측 JSON 구조:
        # {
        #   "file_name": "FLIR3007.jpg",
        #   "objects": [ {label, score, bbox:[x1,y1,x2,y2]}, ... ]
        # }

        # 확장자 제거해서 ID로 사용
        base_name = os.path.splitext(preds_json["file_name"])[0]
        img_id = base_name

        for obj in preds_json["objects"]:
            if obj["score"] >= score_thresh:
                records.append({
                    "img": img_id,
                    "bbox": obj["bbox"],
                    "score": obj["score"]
                })

    # confidence 높은 순으로 정렬
    records.sort(key=lambda x: x["score"], reverse=True)
    return records


# -----------------------------
# GT JSON 로드
# -----------------------------
def load_gts(gt_dir):
    gt_dict = {}

    for gf in glob(os.path.join(gt_dir, "*.json")):
        with open(gf, "r", encoding="utf-8") as f:
            gtj = json.load(f)

        
        
        base_name = os.path.splitext(os.path.basename(gf))[0]
        img_id = base_name

        boxes = []
        for g in gtj["objects"]:
            x1 = g["x"]
            y1 = g["y"]
            x2 = g["x"] + g["width"]
            y2 = g["y"] + g["height"]
            boxes.append([x1, y1, x2, y2])

        gt_dict[img_id] = boxes

    return gt_dict


# -----------------------------
# 평가 (mAP@0.5)
# -----------------------------
def evaluate(pred_dir, gt_dir, iou_thresh=0.5):
    preds = load_preds(pred_dir)
    gts = load_gts(gt_dir)

    npos = sum(len(v) for v in gts.values())
    TP = np.zeros(len(preds))
    FP = np.zeros(len(preds))
    used = {img: [] for img in gts.keys()}

    for i, p in enumerate(preds):
        img, box = p["img"], p["bbox"]
        gt_boxes = gts.get(img, [])
        max_iou, max_j = 0, -1

        for j, gb in enumerate(gt_boxes):
            iou = compute_iou(box, gb)
            if iou > max_iou:
                max_iou, max_j = iou, j

        if max_iou >= iou_thresh and max_j != -1:
            if max_j not in used[img]:
                TP[i] = 1
                used[img].append(max_j)
            else:
                FP[i] = 1
        else:
            FP[i] = 1

    FN = npos - np.sum(TP)
    precision = np.sum(TP) / (np.sum(TP) + np.sum(FP) + 1e-6)
    recall = np.sum(TP) / (np.sum(TP) + FN + 1e-6)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

    # mAP@0.5 계산
    cum_TP = np.cumsum(TP)
    cum_FP = np.cumsum(FP)
    rec = cum_TP / float(npos)
    prec = cum_TP / (cum_TP + cum_FP + 1e-6)

    mrec = np.concatenate(([0.], rec, [1.]))
    mpre = np.concatenate(([0.], prec, [0.]))

    # Precision envelope
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i-1] = max(mpre[i-1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    mAP = np.sum((mrec[idx+1] - mrec[idx]) * mpre[idx+1])

    # 출력
    print("\nEvaluation Results")
    print(f"IoU threshold : {iou_thresh}")
    print(f"TP: {int(np.sum(TP))}, FP: {int(np.sum(FP))}, FN: {int(FN)}")
    print(f"Precision     : {precision:.4f}")
    print(f"Recall        : {recall:.4f}")
    print(f"F1-score      : {f1:.4f}")
    print(f"mAP@0.5       : {mAP:.4f}")


# -----------------------------
# 실행
# -----------------------------
if __name__ == "__main__":
    evaluate(pred_dir="results/json", gt_dir="data/test/gt", iou_thresh=0.5)
