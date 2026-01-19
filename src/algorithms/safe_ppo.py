import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class SafePPO:
    def __init__(self, actor_critic, clip_range=0.2, lr=3e-4,   #test5:lr从3e-4改为1e-3 效果非常差 255.3->75.2 test6:lr=1e-4 初期增长慢 超过100后最终达到259.1
                 value_coef=0.5, entropy_coef=0.01, safety_coef=0.1, 
                 gamma=0.9, gae_lambda=0.95, max_grad_norm=0.5):
        self.actor_critic=actor_critic
        self.clip_range=clip_range #每次最多在什么范围内调整

        self.value_coef=value_coef #三种loss的权重
        self.entropy_coef=entropy_coef
        self.safety_coef=safety_coef

        self.gamma=gamma #gae函数所需
        self.gae_lambda=gae_lambda
        self.max_grad_norm = max_grad_norm  # 保存到实例变量

        self.optimizer=optim.Adam(actor_critic.parameters(),lr=lr)
    
    def select_action(self, state):
        if isinstance(state, np.ndarray):
            state = torch.FloatTensor(state).unsqueeze(0)  # 添加batch维度 把一堆np数组搞成torch张量
        
        with torch.no_grad(): #告诉编译器这里不计算梯度（节约）
            action_probs, value=self.actor_critic(state)
            dist=torch.distributions.Categorical(action_probs) #dist为distributions形 为了用sample和log_prob
            action=dist.sample() #按概率随便选

            log_prob=dist.log_prob(action) #转对数避免数值下溢

        return action.item(), log_prob.item(), value.item() #item()将torch.tensor转化为一个python量（一维）
        
    def compute_gae(self, rewards, values, dones, next_value): #先写更易于理解的版本，并不高效
        T=len(rewards)
        advantages=[] #这一步的value和先前平均value的差值

        #gae从后往前计算
        gae=0.0
        for t in range(T-1, -1, -1):
            if t==T-1:
                next_val=next_value

                if dones[t]:
                    next_non_terminal=0.0
                else:
                    next_non_terminal=1.0
            else:
                next_val=values[t+1]

                if dones[t+1]:
                    next_non_terminal=0.0
                else:
                    next_non_terminal=1.0
            
            # δ = 当前奖励 + 折扣因子 * 下一个价值 - 当前价值
            delta = rewards[t] + self.gamma * next_val * next_non_terminal - values[t]

            # 新GAE = δ + 折扣因子 * λ * (1-done) * 旧GAE
            gae = delta + self.gamma * self.gae_lambda * next_non_terminal * gae

            #以上算法的逻辑: gamma负责考虑未来的奖励 lambda平衡一步法和蒙特卡洛法

            advantages.insert(0,gae)

        advantages=np.array(advantages)
        values=np.array(values)
        returns=advantages+values

        if advantages.std() > 1e-6:  # 只有当标准差足够大时才归一化
            advantages = advantages / advantages.std()

        return advantages, returns
    
    def compute_loss(self, batch): #policy loss, value loss, entropy loss, safety loss
        #batch：一堆经验 obs action reward next_obs done cost...
        """
        计算PPO的总损失，包含4部分：
        1. Policy Loss (策略损失) - PPO核心
        2. Value Loss (价值损失) - 让Critic更准
        3. Entropy Loss (熵损失) - 鼓励探索
        4. Safety Loss (安全损失) - 安全约束
        """
        #提取数据
        state=batch['obs']
        actions=batch['action'].long() #action需要整数索引，但是buffer可能存为float
        advantages=batch['advantage']
        old_log_probs=batch['log_prob']
        returns=batch['return']

        #计算下一步概率与每个状态的价值
        action_probs, state_values=self.actor_critic(state)

        #policy loss部分
        dist=torch.distributions.Categorical(action_probs)
        new_log_probs=dist.log_prob(actions)

        ratio=torch.exp(new_log_probs-old_log_probs)
        clipped_ratio=torch.clamp(ratio,1.0-self.clip_range,1.0+self.clip_range)

        surr1=advantages*ratio
        surr2=advantages*clipped_ratio

        policy_loss=-torch.min(surr1,surr2).mean() #加负号因为要最大化策略

        #value loss部分
        value_loss = nn.functional.mse_loss(
        state_values.squeeze(),  # 网络预测的价值 squeeze把2D压缩成1D
        returns                   # 实际的回报 (从GAE计算)
        )

        #entropy loss部分 H越高 每个动作的概率越平均 越鼓励探索
        entropy=dist.entropy() #H = -Σ (p_i * log(p_i))
        entropy_loss=-entropy.mean() #加负号因为要最大化熵

        #safety loss部分
        if 'cost' in batch:
            safety_loss=batch['cost'].mean()
        else:
            safety_loss=torch.tensor(0.0,device=state.device)

        #几种loss的单位一样吗？
        
        #total_loss
        total_loss = (
        policy_loss +
        self.value_coef * value_loss +
        self.entropy_coef * entropy_loss +
        self.safety_coef * safety_loss
        )

        loss_info = {
        'total_loss': total_loss,
        'policy_loss': policy_loss,
        'value_loss': value_loss,
        'entropy': -entropy_loss,  #返回正熵值
        'safety_loss': safety_loss,
        'ratio_mean': ratio.mean().item(),
        'ratio_std': ratio.std().item(),
        'advantage_mean': advantages.mean().item()
        }

        return loss_info

    def update(self, batch, epochs=4):
        all_losses=[]

        for epoch in range(epochs):
            loss_info=self.compute_loss(batch)

            self.optimizer.zero_grad() #梯度清零 否则会一直累加
            loss_info['total_loss'].backward()

            # 梯度裁剪（防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(),  #parameters存贮着我的神经网络每一层需要优化的信息
                max_norm=self.max_grad_norm  # 限制梯度最大范数为0.5
            )
            # 假设有3个参数，梯度分别是[10.0, -5.0, 20.0]
            # 计算梯度范数 = sqrt(10² + (-5)² + 20²) = sqrt(100+25+400) = sqrt(525) ≈ 22.91
            # 裁剪到max_norm=0.5
            # 缩放因子 = min(1, 0.5/22.91) = min(1, 0.0218) = 0.0218
            # 裁剪后的梯度 = [10*0.0218, -5*0.0218, 20*0.0218] = [0.218, -0.109, 0.436]

            self.optimizer.step() #根据已给出的梯度去优化训练那些参数 step?

            epoch_losses={}
            for key, value in loss_info.items(): #items遍历字典
                if torch.is_tensor(value):
                    epoch_losses[key]=value.item()
                else:
                    epoch_losses[key]=value

            all_losses.append(epoch_losses)
            
        avg_losses = {}
        if all_losses:  #安全检查
            for key in all_losses[0].keys(): #只取0轮 不够健壮但也够用 待优化！！
                avg_losses[key] = np.mean([loss[key] for loss in all_losses]) #将字典all_losses转换为对应key的numpy数组
        
        return avg_losses