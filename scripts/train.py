import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.envs.safe_cartpole import SafeCartpole
SafeCartPoleEnv=SafeCartpole
from src.networks.actor_critic import ActorCritic
from src.algorithms.safe_ppo import SafePPO

"""
#模拟环境
class DummyEnv:
    def __init__(self):
        self.obs_dim=4 #位置 速度 角度 角速度
        self.act_dim=2 #向左或向右
    
    def reset(self):
        obs=np.random.randn(self.obs_dim).astype(np.float32)
        return obs,{}
    
    def step(self, action):
        pass

#模拟网络
class DummyNetwork():
    def __init__(self, obs_dim, act_dim):
        self.obs_dim=obs_dim
        self.act_dim=act_dim

    def __call__(self, action):
        #返回动作概率&价值
        pass

    def parameters(self):
        return [torch.randn(1, requires_grad=True)]  # 虚拟参数
    
#模拟PPO Agent
class DummyPPO:
    def __init__(self, network):
        self.network=network
    
    def select_action(self, state):
        pass

    def update(self, batch):
        pass
"""
if __name__ == "__main__":
    #创建
    env=SafeCartPoleEnv()
    network=ActorCritic(obs_dim=env.obs_dim, act_dim=env.act_dim)
    agent=SafePPO(network)

    #创建buffer
    buffer=[]
    all_rewards=[]

    #创建循环
    num_episodes=500 #test7: 300->500 137.8 怀疑过拟合
    max_steps_per_episodes=500

    for episode in range(num_episodes):
        #先初始化
        obs, info=env.reset()
        episode_reward=0.0
        episode_cost=0.0

        #积累经验
        for step in range(max_steps_per_episodes):
            #选择并执行步骤
            action, log_prob, value=agent.select_action(obs)
            next_obs, reward, cost, done, truncated, info = env.step(action)

            experience = {
                'obs': obs.copy(),
                'action': action,
                'reward': reward,
                'next_obs': next_obs.copy(),
                'done': done,
                'cost': cost,
                'log_prob': log_prob,
                'value': value
            }
            #在Python中，numpy数组和列表是可变对象。如果不使用copy()，存储的是对同一内存位置的引用。
            #当下一次环境更新时，之前存储的所有观察值都会改变

            buffer.append(experience)

            episode_reward+=reward
            episode_cost+=cost
            obs=next_obs

            if done:
                break
        
        all_rewards.append(episode_reward)

        #检查并模拟训练
        if len(buffer)>=10:
            rewards = [exp['reward'] for exp in buffer]
            values = [exp['value'] for exp in buffer]
            dones = [exp['done'] for exp in buffer]

            last_state=buffer[-1]['next_obs']
            with torch.no_grad():
                _, next_value=network(torch.FloatTensor(last_state).unsqueeze(0))
                next_value=next_value.item()

            advantages, returns=agent.compute_gae(rewards, values, dones, next_value)

            batch = {
                'obs': torch.FloatTensor(np.array([e['obs'] for e in buffer])),
                'action': torch.FloatTensor([e['action'] for e in buffer]),
                'reward': torch.FloatTensor([e['reward'] for e in buffer]),
                'value': torch.FloatTensor([e['value'] for e in buffer]),
                'done': torch.FloatTensor([e['done'] for e in buffer]),
                'log_prob': torch.FloatTensor([e['log_prob'] for e in buffer]), #字典推导式 -10: 表示后十个元素
                'advantage': torch.FloatTensor(advantages),
                'return': torch.FloatTensor(returns)
            }

            losses=agent.update(batch) #更新网络

            if episode%10==0:
                print(f"第{episode}次迭代：")
                print(f"  更新结果: total_loss={losses['total_loss']:.4f}, "
                    f"policy_loss={losses['policy_loss']:.4f}, "
                    f"value_loss={losses['value_loss']:.4f}")
                avg_reward = np.mean(all_rewards[-10:])
                print(f"Episode {episode}: 最近10轮平均奖励={avg_reward:.1f}")
    
    print(f"\n=== 训练完成 ===")
    print(f"总episode数: {num_episodes}")
    print(f"最终平均奖励: {np.mean(all_rewards[-20:]):.1f}")
    
    # 保存模型
    torch.save(network.state_dict(), 'safe_ppo_cartpole.pth')
    print("模型已保存到 safe_ppo_cartpole.pth")

    #test1: 80.2