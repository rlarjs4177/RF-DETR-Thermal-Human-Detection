# inference.py
# -*- coding: utf-8 -*-

import os
import json
import cv2
import torch
import numpy as np
from glob import glob
from PIL import Image

from datasets.transforms import make_transforms
from models.rfdetr_model import build_rfdetr_model


# ---------------------------------------------------------
# Utility: convert bbox (cxcywh → xyxy absolute)
# ---------------------------------------------------------
def cxcywh_to_xyxy_abs(box, img_w, img_h):
    cx, cy, w, h = box.tolist()
    x1 = (cx - w/2) * img_w
    y1 = (cy - h/2) * img_h
    x2 = (cx + w/2) * img_w
    y2 = (cy + h/2) * img_h
    return int(x1), int(y1), int(x2), int(y2)


# ---------------------------------------------------------
# Main Function
# ---------------------------------------------------------
def main():

    # ---------------------------
    # Load Config
    # ---------------------------
    import yaml
    with open("configs/thermal.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    image_size = cfg["dataset"]["image_size"]
    num_classes = cfg["model"]["num_classes"]
    backbone_name = cfg["model"]["backbone"]
    num_queries = cfg["model"]["num_queries"]

    out_dir = "results"
    vis_dir = os.path.join(out_dir, "vis")
    json_dir = os.path.join(out_dir, "json")

    os.makedirs(vis_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    # ---------------------------
    # Model Load
    # ---------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading RF-DETR model...")
    model = build_rfdetr_model(
        num_classes=num_classes,
        backbone_name=backbone_name,
        num_queries=num_queries
    ).to(device)

    ckpt_path = os.path.join(cfg["output"]["dir"], "best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()
    print("Model loaded successfully!")

    # ---------------------------
    # Load Test Images
    # ---------------------------
    test_dir = "data/test/image"
    image_list = sorted(glob(os.path.join(test_dir, "*.jpg")) +
                        glob(os.path.join(test_dir, "*.png")))

    print(f"Total Test Images: {len(image_list)}")

    # ---------------------------
    # Transform (only resize+norm)
    # ---------------------------
    transform = make_transforms(image_size=image_size, train=False)

    # ---------------------------
    # Inference Loop
    # ---------------------------
    for img_path in image_list:
        file_name = os.path.basename(img_path)

        # =======================================
        # 1) Load Image
        # =======================================
        orig_img = Image.open(img_path).convert("RGB")
        img_w, img_h = orig_img.size

        img, _ = transform(orig_img, {})
        img = img.unsqueeze(0).to(device)   # [1,3,H,W]

        # =======================================
        # 2) Model Forward
        # =======================================
        with torch.no_grad():
            outputs = model(img)

        # ---------------------------------------
        # outputs:
        #   pred_logits: [B, Q, C]
        #   pred_boxes:  [B, Q, 4]
        # ---------------------------------------

        pred_logits = outputs["pred_logits"]     # [1,300,2]
        pred_boxes = outputs["pred_boxes"]       # [1,300,4]

        # 안전한 차원 체크
        if pred_logits.dim() != 3:
            raise ValueError(f"pred_logits shape ERROR: {pred_logits.shape}")

        pred_logits = pred_logits[0]   # [300,2]
        pred_boxes  = pred_boxes[0]    # [300,4]

        # =======================================
        # 3) Scores & filtering
        # =======================================
        probs = pred_logits.softmax(-1)     # [300,2]
        scores = probs[:, 0]                # class 0 = "Person"

        keep = scores > 0.5

        scores = scores[keep]
        boxes = pred_boxes[keep]

        # =======================================
        # 4) Convert bbox to absolute coords
        # =======================================
        results = []
        abs_boxes = []

        for score, box in zip(scores, boxes):
            x1, y1, x2, y2 = cxcywh_to_xyxy_abs(box.cpu(), img_w, img_h)

            results.append({
                "label": "Person",
                "score": float(score.cpu()),
                "bbox": [x1, y1, x2, y2]
            })

            abs_boxes.append((x1, y1, x2, y2, float(score)))

        # =======================================
        # 5) Save Visualization (vis/)
        # =======================================
        img_cv = cv2.cvtColor(np.array(orig_img), cv2.COLOR_RGB2BGR)

        for (x1, y1, x2, y2, sc) in abs_boxes:
            cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_cv, f"person:{sc:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        vis_path = os.path.join(vis_dir, file_name)
        cv2.imwrite(vis_path, img_cv)

        # =======================================
        # 6) Save JSON (json/)
        # =======================================
        save_json = {
            "file_name": file_name,
            "objects": results
        }

        json_path = os.path.join(
            json_dir,
            file_name.replace(".jpg", ".json").replace(".png", ".json")
        )

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(save_json, f, indent=4, ensure_ascii=False)

        print(f"Saved: {file_name}")

    print("Inference Completed!")


if __name__ == "__main__":
    main()
