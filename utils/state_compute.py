# utils/state_compute.py
import torch

def compute_state_matrix(model, dataloader, device):
    model.eval()
    all_states = []

    with torch.no_grad():
        for images, _ in dataloader:
            images = images.to(device)
            outputs = torch.sigmoid(model(images))  # Probabilities ∈ (0, 1)
            all_states.append(outputs.cpu())

    return torch.cat(all_states, dim=0)  # [N x C]
