# models/critic.py
import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=256):
        super(Critic, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1) 
        )

    def forward(self, x):
        return self.net(x)
