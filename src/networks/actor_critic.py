import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim):
        super().__init__()

        self.shared_layer1=nn.Linear(obs_dim,128)
        self.norm1=nn.LayerNorm(128) #normalized = (features - mean) / std
        self.shared_layer2=nn.Linear(128,64) #test4: 将第一层和norm1改成128维 最高达362.9，但最终仅为255.3
        self.norm2=nn.LayerNorm(64)
        self.actor_head=nn.Linear(64,act_dim)
        self.critic_head=nn.Linear(64,1)

        self.activation=nn.Tanh() #test2:将ReLU换成了Tanh 平均奖励从80.2直接增长至136.9

    def forward(self, obs):
        features=self.shared_layer1(obs)
        features=self.norm1(features)
        features=self.activation(features)
        features=self.shared_layer2(features)
        features=self.norm2(features)     #test3:加入两层归一化后 平均奖励从136.9剧增至254.2 原理：强制都在同一条件下学习 学习效率提高！
        features=self.activation(features) #并且根据tanh函数性质 归一化后学习效率显著增大 在（-1，1）间的梯度明显

        action_logits=self.actor_head(features)
        action_probs=torch.softmax(action_logits,dim=-1) #检查概率和为1

        state_value=self.critic_head(features)

        return action_probs, state_value
    
"""
torch.softmax是一种概率归一化 它保证和为一且突出特征（最大值&最小值）
除此之外还有min-max，L1，L2归一化等等 具体他们有什么区别？ 留一个问题 2026.01.14
"""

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
"""
