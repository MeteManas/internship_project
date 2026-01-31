
import torch

def compute_reward(model, dataloader, device):
    model.eval()
    total_error = 0
    num_samples = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            preds = torch.sigmoid(model(images))

            error = torch.abs(preds - labels).sum(dim=1)  # Sum over class axis
            total_error += error.sum().item()
            num_samples += len(images)

    return total_error / num_samples
