import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from src.envs.safe_cartpole import SafeCartpole
from src.networks.actor_critic import ActorCritic
from src.algorithms.safe_ppo import SafePPO

import yaml

def load_config(): #想用yaml但是还没完成

    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # 项目根目录
        'configs',  # configs文件夹
        'default.yaml'  # 文件名
    )

    with open(config_path,'r',encoding='utf-8') as f:
        config=yaml.safe_load(f)
    return config

if __name__ == "__main__":
    config=load_config()

    print("\n" + "="*50)
    print("训练配置信息:")
    print(f"  训练轮数: {config['train']['num_episodes']}")
    print(f"  网络维度: {config['network']['hidden_dim']}")
    print(f"  学习率: {config['ppo']['learning_rate']}")
    print(f"  安全系数: {config['ppo']['safety_coef']}")
    print("="*50 + "\n")

    env=SafeCartpole(max_angle=config['env']['max_angle'])

    network=ActorCritic(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        hidden_dim=config['network']['hidden_dim'],
        use_layernorm=config['network']['use_layernorm'],
        activation=config['network']['activation']
    )

    agent = SafePPO(
        network,
        clip_range=config['ppo']['clip_range'],
        lr=config['ppo']['learning_rate'],
        value_coef=config['ppo']['value_coef'],
        entropy_coef=config['ppo']['entropy_coef'],
        safety_coef=config['ppo']['safety_coef'],
        gamma=config['ppo']['gamma'],
        gae_lambda=config['ppo']['gae_lambda'],
        max_grad_norm=config['ppo']['max_grad_norm']
    )

    num_episodes = config['train']['num_episodes']
    max_steps_per_episodes = config['train']['max_steps']
    batch_size = config['train']['batch_size']
    update_epochs = config['train']['update_epochs']
    print_interval = config['logging']['print_interval']
    model_path = config['logging']['model_path']  #用于保存模型

    #创建buffer
    buffer=[]
    all_rewards=[]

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
        if len(buffer)>=batch_size or done:
            rewards = [exp['reward'] for exp in buffer]
            values = [exp['value'] for exp in buffer]
            dones = [exp['done'] for exp in buffer]

            last_state=buffer[-1]['next_obs']
            with torch.no_grad():
                _, next_value=network(torch.FloatTensor(last_state).unsqueeze(0))
                next_value=next_value.item()

            advantages, returns=agent.compute_gae(rewards, values, dones, next_value)

            if advantages.std() > 1e-6:
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
            if returns.std() > 1e-6:
                returns = (returns - returns.mean()) / (returns.std() + 1e-8) #returns归一化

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

            losses=agent.update(batch,epochs=update_epochs) #更新网络

            if episode%print_interval==0:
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