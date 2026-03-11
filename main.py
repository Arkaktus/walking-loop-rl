import random
import gymnasium as gym
import osmnx as osm
import numpy as np


#state = timeGoal, timeCurrent, timeToComeback
class MapEnv(gym.Env):
    def __init__(self, sizeMap : int = 100):
        self.time_to_comeback = None
        self.current_time = None
        self.goal_time = None
        self.graphToList = None
        self.agent_position = None
        self.goal_position = None
        self.graph = osm.graph_from_place(query= "Wemmel, Belgium", network_type= "walk")
        self.observation_space = gym.spaces.Box(low= 0, high= 1, shape=(3,), dtype= np.float32)
        self.action_space = gym.spaces.Discrete(n= 2, seed= 10)

    def reset(self, **kwargs):
        self.graphToList = list(self.graph)
        self.agent_position = random.choice(self.graphToList)
        self.goal_position = self.agent_position
        self.goal_time = random.randint(5,50)/50
        self.current_time = 0
        self.time_to_comeback = 0
        return np.array([self.goal_time, self.current_time, self.time_to_comeback]), {}
