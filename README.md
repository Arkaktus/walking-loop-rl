# Walking-loop recommender with reinforcement learning

An RL agent that plans a walking loop of a chosen duration (5 to 50 minutes), starting and ending at the same place, on real street data from OpenStreetMap.

Project for a reinforcement learning seminar (2026). The map used is Wemmel, Belgium.

## How it works

- **Map**: the walkable street network is downloaded with OSMnx and handled as a graph with NetworkX. Walking speed is assumed to be 5 km/h.
- **Environment**: a custom Gymnasium environment. At each intersection the agent looks at one neighbouring street at a time and has 2 actions: *take it* or *look at the next one*.
- **Observation** (4 values, normalised): time needed to get home through the candidate street, target duration, time walked so far, time needed to get home from the current position.
- **Reward**:
  - small reward at each step when "time walked + time to get home" stays close to the target
  - big bonus when the agent gets back home within 2 minutes of the target (smaller bonus within 5 minutes)
  - penalty when the walk goes on too long
- **Training**: PPO from Stable-Baselines3, 75,000 steps, with a smoothed learning curve of the episode returns.

## Run it

```bash
pip install gymnasium stable-baselines3 osmnx networkx numpy matplotlib
python main.py
```

The script downloads the map, trains the agent and shows the learning curve.

## Tech

Python, Gymnasium, Stable-Baselines3 (PPO), OSMnx, NetworkX, NumPy, Matplotlib
