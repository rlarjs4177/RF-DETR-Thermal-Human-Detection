# train.py
# -*- coding: utf-8 -*-

import os
import yaml
import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets.coco_thermal import COCOThermalDataset
from datasets.transforms import make_transforms

from models.rfdetr_model import build_rfdetr_model
from engine.matcher import HungarianMatcher
from engine.criterion import SetCriterion
from engine.train_utils import evaluate


def collate_fn(batch):
    imgs, tgts = zip(*batch)
    return torch.stack(imgs), list(tgts)


# ---------------------------------------------------------
# 로그 저장 함수
# ---------------------------------------------------------
def write_log(filepath, text):
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)


# ---------------------------------------------------------
# 메인 함수
# ---------------------------------------------------------
def main():

    # Load config
    with open("configs/thermal.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    train_cfg = cfg["training"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    out_cfg = cfg["output"]

    # Output folder
    os.makedirs(out_cfg["dir"], exist_ok=True)
    log_file = os.path.join(out_cfg["dir"], "log.txt")

    # dataset
    train_set = COCOThermalDataset(
        cfg["dataset"]["train_img"],
        cfg["dataset"]["train_ann"],
        transforms=make_transforms(cfg["dataset"]["image_size"], train=True)
    )
    val_set = COCOThermalDataset(
        cfg["dataset"]["val_img"],
        cfg["dataset"]["val_ann"],
        transforms=make_transforms(cfg["dataset"]["image_size"], train=False)
    )

    train_loader = DataLoader(
        train_set,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_set,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
        collate_fn=collate_fn
    )

    # model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_rfdetr_model(
        num_classes=model_cfg["num_classes"],
        backbone_name=model_cfg["backbone"],
        num_queries=model_cfg["num_queries"]
    ).to(device)

    # matcher + criterion
    matcher = HungarianMatcher(
        class_cost=loss_cfg["class_cost"],
        bbox_cost=loss_cfg["bbox_cost"],
        giou_cost=loss_cfg["giou_cost"],
    )

    weight_dict = {
        "loss_ce": 1.0,
        "loss_bbox": loss_cfg["bbox_cost"],
        "loss_giou": loss_cfg["giou_cost"]
    }

    criterion = SetCriterion(
        model_cfg["num_classes"],
        matcher,
        weight_dict,
        loss_cfg["eos_coef"],
        losses=["labels", "boxes"]
    ).to(device)

    # optimizer
    param_dicts = [
        {
            "params": [p for n, p in model.named_parameters()
                       if "backbone" not in n and p.requires_grad],
            "lr": train_cfg["lr"],
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if "backbone" in n and p.requires_grad],
            "lr": train_cfg["lr_backbone"],
        },
    ]

    optimizer = torch.optim.AdamW(
        param_dicts,
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"]
    )

    # ---------------- Training Loop ----------------
    best_loss = float("inf")
    write_log(log_file, "====== RF-DETR TRAINING START ======")

    for epoch in range(1, train_cfg["epochs"] + 1):

        model.train()
        total_losses = []

        for imgs, targets in train_loader:
            imgs = imgs.to(device)
            targets = [
                {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                 for k, v in t.items()}
                for t in targets
            ]

            outputs = model(imgs)

            # 매 epoch 첫 batch에서 thermal_weight 로그
            if len(total_losses) == 0:
                tw = outputs["thermal_weight"]
                print(
                    f"[Epoch {epoch} | Thermal Weight]",
                    f"min={tw.min().item():.4f}",
                    f"mean={tw.mean().item():.4f}",
                    f"max={tw.max().item():.4f}",
                )

            loss_dict = criterion(outputs, targets)

            loss = (
                loss_dict["loss_ce"] +
                loss_dict["loss_bbox"] +
                loss_dict["loss_giou"]
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), train_cfg["grad_clip_max_norm"]
            )
            optimizer.step()

            total_losses.append(float(loss.detach().cpu()))

        train_loss = float(np.mean(total_losses))
        val_loss = evaluate(model, criterion, val_loader, device)

        # 로그 저장
        log_text = f"[Epoch {epoch}] Train {train_loss:.4f} | Val {val_loss:.4f}"
        write_log(log_file, log_text)

        # best model 저장
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), os.path.join(out_cfg["dir"], "best.pth"))
            write_log(log_file, f"Best model updated at epoch {epoch}")

        # epoch_xx.pth 저장
        if epoch % out_cfg["save_every"] == 0:
            ckpt_path = os.path.join(out_cfg["dir"], f"epoch_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            write_log(log_file, f"Saved checkpoint: epoch_{epoch}.pth")

    write_log(log_file, "====== TRAINING END ======")


if __name__ == "__main__":
    main()
