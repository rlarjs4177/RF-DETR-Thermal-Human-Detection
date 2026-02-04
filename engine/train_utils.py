# engine/train_utils.py
import torch
import numpy as np

@torch.no_grad()
def evaluate(model, criterion, data_loader, device):
    model.eval()
    criterion.eval()

    loss_list = []

    for imgs, targets in data_loader:
        imgs = imgs.to(device)
        targets = [
            {k: v.to(device) if isinstance(v, torch.Tensor) else v
             for k, v in t.items()}
            for t in targets
        ]

        outputs = model(imgs)
        loss_dict = criterion(outputs, targets)

        total_loss = (
            loss_dict["loss_ce"] +
            loss_dict["loss_bbox"] +
            loss_dict["loss_giou"]
        )

        loss_list.append(float(total_loss.cpu()))

    return float(np.mean(loss_list))
