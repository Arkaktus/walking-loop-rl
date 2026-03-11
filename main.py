import random
import gymnasium as gym
import osmnx as osm
import numpy as np


#state = timeGoal, timeCurrent, timeToComeback
class MapEnv(gym.Env):
    def __init__(self, sizeMap : int = 100):
        self.agent_position = np.array([np.random.randint(100), np.random.randint(100)], dtype= np.int32)
        self.goal_position = np.array([np.random.randint(100), np.random.randint(100)], dtype=np.int32)
        self.observation_space = gym.spaces.Box(low= 0, high= 1, shape=