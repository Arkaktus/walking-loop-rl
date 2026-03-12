import random
import gymnasium as gym
import osmnx as osm
import numpy as np
import stable_baselines3 as sb3
from networkx.algorithms.shortest_paths.generic import shortest_path_length
import matplotlib.pyplot as plt

#state = choosen direction to get back home,timeGoal, timeCurrent, timeToComeback
class MapEnv(gym.Env):
    def __init__(self):
        self.dict_pos_node = None
        self.distance_pos_node = None
        self.direction_time_get_home = None
        self.time_to_comeback = None
        self.current_time = None
        self.goal_time = None
        self.graphToList = None
        self.agent_position = None
        self.goal_position = None
        self.candidate_node = None
        self.graph = osm.graph_from_place(query= "Wemmel, Belgium", network_type= "walk")
        self.observation_space = gym.spaces.Box(low= 0, high= 1, shape=(4,), dtype= np.float32)
        self.action_space = gym.spaces.Discrete(n= 2, seed= 10)

    def reset(self, **kwargs):
        self.direction_time_get_home = 0
        self.graphToList = list(self.graph)
        self.agent_position = random.choice(self.graphToList)
        self.goal_position = self.agent_position
        self.goal_time = random.randint(5,50)/50
        self.current_time = 0
        self.time_to_comeback = 0
        nodes_from_cur_position = self.graph.neighbors(self.agent_position)
        self.candidate_node = next(nodes_from_cur_position)
        return np.array([self.direction_time_get_home ,self.goal_time, self.current_time, self.time_to_comeback]), {}

    def step(self, action):
        nodes_from_cur_position = self.graph.neighbors(self.agent_position)
        if action == 1 :
            self.dict_pos_node = self.graph[self.agent_position][self.candidate_node][0]
            self.distance_pos_node = self.dict_pos_node["length"]
            self.agent_position = self.candidate_node
            self.current_time += (self.distance_pos_node * 60) / 5000
            path = shortest_path_length(self.graph, self.candidate_node, self.goal_position, weight= "length")
            nodes_from_cur_position = self.graph.neighbors(self.agent_position)
            self.candidate_node = next(nodes_from_cur_position)
        if action == 0 :
            try:
                self.candidate_node = next(nodes_from_cur_position)
            except StopIteration:
                nodes_from_cur_position = self.graph.neighbors(self.agent_position)
                self.candidate_node = next(nodes_from_cur_position)

        self.path_back_home()
        dist_candidate = shortest_path_length(self.graph, self.candidate_node, self.goal_position, weight="length")
        self.direction_time_get_home = (dist_candidate * 60) / 5000
        terminated = (self.agent_position == self.goal_position) and (self.current_time > 0)
        truncated = self.current_time > 60
        if self.time_to_comeback
        reward = 1.0 if terminated else 0.0
        obs = np.array([self.direction_time_get_home/50, self.goal_time, self.current_time/50, self.time_to_comeback/50],dtype=np.float32)
        return obs, reward, terminated, truncated, {}

    def path_back_home(self):
        distance_back_home = shortest_path_length(self.graph, self.agent_position, self.goal_position, weight= "length")
        self.time_to_comeback = (distance_back_home * 60) / 5000


env = MapEnv()
env = gym.wrappers.RecordEpisodeStatistics(env)

agent = sb3.PPO("MlpPolicy", env, verbose=1)
agent.learn(total_timesteps=20000)

# Re-run this cell: Check what happens if you add noise to the temperature sensor 0.1, 0.5, 1.0

plt.plot(env.return_queue)
plt.show()