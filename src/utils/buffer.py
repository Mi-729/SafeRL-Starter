import numpy as np
import torch

class ReplayBuffer:
    def __init__(self, capacity, obs_dim, act_dim): #capacity为缓存容量
        self.capacity=capacity
        self.obs_dim=obs_dim
        self.act_dim=act_dim

        #一共需要6+2个量来描述一次训练
        self.obs_buf=np.zeros((capacity, obs_dim),dtype=np.float32)
        self.next_obs_buf=np.zeros((capacity, obs_dim),dtype=np.float32)
        self.act_buf=np.zeros((capacity, act_dim),dtype=np.float32)

        self.reward_buf=np.zeros(capacity,dtype=np.float32)
        self.cost_buf=np.zeros(capacity,dtype=np.float32)
        self.done_buf=np.zeros(capacity,dtype=np.bool_)

        self.log_prob_buf=np.zeros(capacity,dtype=np.float32)
        self.value_buf=np.zeros(capacity,dtype=np.float32)

        self.ptr=0
        self.size=0

    #一个状态需要6+2个量来存：obs action reward next_obs done cost
    def store(self, obs, action, reward, next_obs, done, cost, log_prob, value):
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr]=action
        self.reward_buf[self.ptr]=reward
        self.cost_buf[self.ptr]=cost
        self.done_buf[self.ptr]=done
        #新增0115
        self.log_prob_buf[self.ptr]=log_prob
        self.value_buf[self.ptr]=value

        if done:
            self.next_obs_buf[self.ptr]=np.zeros_like(obs)
        else:
            self.next_obs_buf[self.ptr]=next_obs

        self.ptr=(self.ptr+1)%self.capacity
        self.size=min(self.size+1,self.capacity)

    def sample(self, batch_size):
        idxs=np.random.randint(0,self.size,size=batch_size)

        batch = {
            'obs': torch.FloatTensor(self.obs_buf[idxs]),
            'next_obs': torch.FloatTensor(self.next_obs_buf[idxs]),
            'action': torch.FloatTensor(self.act_buf[idxs]),
            'reward': torch.FloatTensor(self.reward_buf[idxs]),
            'cost': torch.FloatTensor(self.cost_buf[idxs]),
            'done': torch.FloatTensor(self.done_buf[idxs]),
            'log_prob': torch.FloatTensor(self.log_prob_buf[idxs]),
            'value':  torch.FloatTensor(self.value_buf[idxs])
        }

        return batch
    
    # Pytorch张量优势：
    # 1. PyTorch张量支持GPU计算和自动微分
    # 2. 神经网络需要PyTorch张量作为输入
    # 3. PyTorch张量可以计算梯度，NumPy不能

    def __len__(self):
        return self.size