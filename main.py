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
        self.path = None
        self.neighbor_index = None
        self.time_to_comeback_next_it = None
        self.time_to_comeback = None
        self.dict_pos_node = None
        self.distance_pos_node = None
        self.direction_time_get_home = None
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
        self.step_count = 0
        self.neighbor_index = 0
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
        nodes_from_cur_position = list(self.graph.neighbors(self.agent_position))

        if action == 1:
            self.neighbor_index = 0
            self.dict_pos_node = self.graph[self.agent_position][self.candidate_node][0]
            self.distance_pos_node = self.dict_pos_node["length"]
            self.agent_position = self.candidate_node
            self.current_time += (self.distance_pos_node * 60) / 5000
            self.path = shortest_path_length(self.graph, self.candidate_node, self.goal_position, weight="length")
            nodes_from_cur_position = list(self.graph.neighbors(self.agent_position))
            self.candidate_node = nodes_from_cur_position[self.neighbor_index]

        if action == 0:
            self.neighbor_index = (self.neighbor_index + 1) % len(nodes_from_cur_position)
            self.candidate_node = nodes_from_cur_position[self.neighbor_index]

        self.path_back_home()

        dist_candidate = shortest_path_length(self.graph, self.candidate_node, self.goal_position, weight="length")
        self.direction_time_get_home = (dist_candidate * 60) / 5000

        terminated = (
                shortest_path_length(self.graph, self.agent_position, self.goal_position, weight="length") < 50
                and self.current_time > 1
        )
        self.step_count += 1
        truncated = self.current_time > 60 or self.step_count > 300
        reward = 0.0

        if action == 0:
            reward -= 0.01

        goal_minutes = self.goal_time * 50

        # Dense reward : est-ce qu'on est "sur la bonne trajectoire" ?
        # current_time + time_to_comeback = estimation du temps total de la balade
        time_projection = self.current_time + self.time_to_comeback_next_it
        error = abs(time_projection - goal_minutes)
        reward += max(0.0, 1.0 - error * 0.02)  # était 0.5 et 0.02  # petit reward si la projection est bonne

        if terminated:
            if abs(self.current_time - goal_minutes) <= 2:
                reward += 15.0
            elif abs(self.current_time - goal_minutes) <= 5:
                reward += 7.0
            else:
                reward += 1.0

        if truncated:
            reward -= 5.0

        # Mise à jour de time_to_comeback APRES la comparaison
        self.time_to_comeback = self.time_to_comeback_next_it

        obs = np.array(
            [self.direction_time_get_home / 50, self.goal_time, self.current_time / 50, self.time_to_comeback / 50],
            dtype=np.float32
        )
        return obs, reward, terminated, truncated, {}

    def path_back_home(self):
        distance_back_home = shortest_path_length(self.graph, self.agent_position, self.goal_position, weight= "length")
        self.time_to_comeback_next_it = (distance_back_home * 60) / 5000


env = MapEnv()
env = gym.wrappers.RecordEpisodeStatistics(env, buffer_length=75000)

agent = sb3.PPO("MlpPolicy", env, verbose=1)
agent.learn(total_timesteps=75000)

returns = list(env.return_queue)
window = 20
smoothed = np.convolve(returns, np.ones(window)/window, mode='valid')
#plt.plot(returns, alpha=0.3, label='raw')
plt.plot(smoothed, label=f'smoothed ({window})')
plt.legend()
plt.show()