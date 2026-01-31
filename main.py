import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
import random
import sys
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, f1_score

from models.classifier import MultiLabelResNet
from models.actor_net import Actor
from models.critic import Critic
sys.path.append(".")
from data.dataset import VOCDataset
from ppo.replay_buffer import ReplayBuffer
from ppo.ppo_trainer import PPO
from utils.state_compute import compute_state_matrix
from utils.reward import compute_reward

#  Config
NUM_CLASSES = 20
INIT_LABEL_SIZE = 600
ADD_LABEL_PER_ROUND = 100
ROUNDS = 10
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#  Prepare Dataset
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])
full_dataset = VOCDataset("data/voc2007", image_set="train", transform=transform)
test_dataset = VOCDataset("data/voc2007", image_set="test", transform=transform)
val_dataset  = VOCDataset("data/voc2007", image_set="val", transform=transform)

indices = list(range(len(full_dataset)))
random.shuffle(indices)
labeled_indices = indices[:INIT_LABEL_SIZE]
unlabeled_indices = indices[INIT_LABEL_SIZE:]

#  Initialize Models
classifier = MultiLabelResNet(NUM_CLASSES).to(DEVICE)
actor = Actor(NUM_CLASSES).to(DEVICE)
critic = Critic(NUM_CLASSES).to(DEVICE)
ppo_agent = PPO(actor, critic)
buffer = ReplayBuffer()

reward_per_round = []

#  Active Learning Loop
for round_id in range(ROUNDS):
    print(f"\n[Round {round_id+1}/{ROUNDS}] Training classifier on {len(labeled_indices)} samples")

    # 1. Train classifier
    train_loader = DataLoader(Subset(full_dataset, labeled_indices), batch_size=16, shuffle=True)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-4)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    classifier.train()
    for epoch in range(1):
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(classifier(x), y)
            loss.backward()
            optimizer.step()

    # 2. Compute states
    if len(unlabeled_indices) == 0:
        print(" No more unlabeled samples. Ending loop.")
        break

    print(f"[INFO] Unlabeled pool size: {len(unlabeled_indices)}")
    unlabeled_loader = DataLoader(Subset(full_dataset, unlabeled_indices), batch_size=16)
    state_matrix = compute_state_matrix(classifier, unlabeled_loader, DEVICE)

    # 3. Actor selects top-K
    with torch.no_grad():
        scores = actor(state_matrix.to(DEVICE)).cpu()

    if scores.dim() > 1:
        scores = scores.squeeze(-1)

    if scores.numel() == 0:
        print(" No scores. Skipping.")
        continue

    assert scores.shape[0] == len(unlabeled_indices), "Score shape mismatch"
    k = min(ADD_LABEL_PER_ROUND, len(scores))

    if k == 0:
        print("k=0, skip.")
        continue

    print(f"[INFO] Selecting top {k} from {len(scores)}")
    selected_indices = scores.topk(k).indices.tolist()

    selected_global = [unlabeled_indices[i] for i in selected_indices]
    labeled_indices.extend(selected_global)
    unlabeled_indices = [i for i in unlabeled_indices if i not in selected_global]

    # 5. Reward
    reward_loader = DataLoader(Subset(full_dataset, selected_global), batch_size=16)
    reward = compute_reward(classifier, reward_loader, DEVICE)
    reward_per_round.append(reward)

    # 6. PPO Update
    state_matrix = state_matrix.to(DEVICE)
    scores = scores.to(DEVICE)
    log_probs = torch.log(scores + 1e-6).to(DEVICE)

    buffer.store(state_matrix, scores, [reward], log_probs)
    ppo_agent.update(buffer)
    buffer.clear()

    print(f" Added {k} new samples, total labeled: {len(labeled_indices)}")
    print(f" Reward: {reward:.4f}")

# Save final model
torch.save(classifier.state_dict(), "final_classifier.pth")
print("\n🎉 Training complete. Final labeled set size:", len(labeled_indices))

# Plot Rewards vs Round
plt.figure(figsize=(8, 4))
plt.plot(range(1, len(reward_per_round)+1), reward_per_round, marker='o')
plt.xlabel("Round")
plt.ylabel("Reward")
plt.title("Reward vs Round")
plt.grid(True)
plt.show()

# Final Evaluation
classifier.eval()
val_loader = DataLoader(val_dataset, batch_size=16)
y_true, y_pred = [], []

with torch.no_grad():
    for x, y in val_loader:
        x = x.to(DEVICE)
        outputs = torch.sigmoid(classifier(x)).cpu()
        y_true.append(y)
        y_pred.append(outputs)

y_true = torch.cat(y_true).numpy()
y_pred = torch.cat(y_pred).numpy()

map_score = average_precision_score(y_true, y_pred, average='macro')
f1_macro = f1_score(y_true, y_pred > 0.5, average='macro')

print(f"\nFinal Test mAP: {map_score:.4f}")
print(f" Final Test F1 Score: {f1_macro:.4f}")
