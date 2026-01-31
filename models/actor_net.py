# models/actor.py
import torch.nn as nn

class Actor(nn.Module):
    def __init__(self, input_dim=20, hidden_dim=256):
        super(Actor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),   
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  
