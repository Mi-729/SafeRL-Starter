import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.shared_layer1=nn.Linear(obs_dim,64)
        self.shared_layer2=nn.Linear(64,64)
        self.actor_head=nn.Linear(64,act_dim)
        self.critic_head=nn.Linear(64,1)

        self.activation=nn.ReLU()

    def forward(self, obs):
        features=self.shared_layer1(obs)
        features=self.activation(features)
        features=self.shared_layer2(features)
        features=self.activation(features)

        action_logits=self.actor_head(features)
        action_probs=torch.softmax(action_logits,dim=-1) #检查概率和为1？？

        state_value=self.critic_head(features)

        return action_probs, state_value
    
"""
torch.softmax是一种概率归一化 它保证和为一且突出特征（最大值）
除此之外还有min-max，L1，L2归一化等等 具体他们有什么区别？ 留一个问题 2026.01.14
"""


if __name__ == "__main__":
    obs_dim=4
    act_dim=2
    network=ActorCritic(obs_dim,act_dim)

    test_obs=torch.randn(5,obs_dim)
    
    action_probs, state_value=network(test_obs)

    print(f"动作概率：{action_probs}")
    print(f"状态价值：{state_value}")
    print(f"输入形状: {test_obs.shape}")
    print(f"动作概率形状: {action_probs.shape}")
    print(f"状态价值形状: {state_value.shape}")


