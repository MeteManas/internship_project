import torch
import torch.nn.functional as F

class PPO:
    def __init__(self, actor, critic, actor_lr=1e-4, critic_lr=1e-3, gamma=0.99, eps_clip=0.2):
        self.actor = actor
        self.critic = critic
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=critic_lr)

    def compute_advantages(self, rewards, values):
        returns = []
        G = 0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        
        returns = torch.tensor(returns, dtype=torch.float32, device=values.device)
        advantages = returns - values[:len(returns)]
        return returns, advantages

    def update(self, memory):
        device = next(self.actor.parameters()).device

        states = torch.stack(memory.states).to(device)
        actions = torch.stack(memory.actions).to(device)
        rewards = torch.tensor(memory.rewards, dtype=torch.float32, device=device)
        old_log_probs = torch.stack(memory.old_log_probs).detach().to(device)

        values = self.critic(states).squeeze()
        if values.dim() == 0:
            values = values.unsqueeze(0)

        returns, advantages = self.compute_advantages(rewards, values)
        advantages = advantages.detach()

        for _ in range(4):  # PPO update steps
            logits = self.actor(states).squeeze()
            new_log_probs = torch.log(logits + 1e-6)

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            pred_values = self.critic(states).squeeze()
            if pred_values.dim() == 0:
                pred_values = pred_values.unsqueeze(0)
            if returns.dim() == 0:
                returns = returns.unsqueeze(0)

            critic_loss = F.mse_loss(pred_values[:len(returns)], returns)

            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()
