import gymnasium as gym
import numpy as np

class SafeCartpole:
    def __init__(self, max_angle=0.2):
        self.env = gym.make('CartPole-v1') #加载包中自带环境
        self.max_angle=max_angle
        self.unsafe_steps=0
        self.total_steps=0

        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = self.env.action_space.n
    
    def reset(self):
        obs, info=self.env.reset()  #obs=(位置，速度，角度，角速度)
        return obs, info
    
    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action) #CartPole作为物理模拟器 在这里已经更新了obs CartPole环境保持着自己的状态
        angle = obs[2]

        if(abs(angle)>self.max_angle):
            cost=1
        else:
            cost=0
        
        self.total_steps+=1
        if cost!=0:
            self.unsafe_steps+=1

        info['cost'] = cost   #info是额外信息 一般装需要的调试信息
        info['angle'] = angle
        info['safe'] = (cost == 0.0)
        info['max_angle'] = self.max_angle

        return obs, reward, cost, done, truncated, info #增加了cost 并更新了info

    def get_safety_states(self):
        if self.total_steps==0:
            return 0.0
        else:
            return self.unsafe_steps/self.total_steps
        
    def render(self):
        return self.env.render()
    
    def close(self):
        self.env.close()

if __name__ == "__main__":
    print("测试执行：")
    print("obs结构：(位置，速度，角度，角速度)")

    env=SafeCartpole(max_angle=0.01) #不安全测试

    obs, info=env.reset()
    print(f"初始状态：{obs}")
    print(f"初始额外信息：{info}")

    print("\n执行五步")
    for i in range(5):
        action=i%2 #以此种走法
        obs, reward, cost, done, truncated, info=env.step(action)

        print(f"目前状态：{obs}")
        print(f"目前奖励：{reward}")
        print(f"目前成本：{cost}")
        print(f"已完成？{done}")
        if info['safe']:
            print("当前安全")
        else:
            print("不安全！")
        
    print(f"总步数：{env.total_steps}")
    print(f"危险步数：{env.unsafe_steps}")
    print(f"危险率：{env.unsafe_steps/env.total_steps}")