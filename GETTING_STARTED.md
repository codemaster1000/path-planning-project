# Getting Started Guide

Quick tutorial for using the path planning algorithms.

## Installation

```bash
cd ~/path_plannning
colcon build
source install/setup.bash
```

## Quick Test

```bash
# Test each algorithm
python3 -m astar_planner.quickstart
python3 -m rrt_planner.quickstart
python3 -m rrt_star_planner.quickstart

# Run unified benchmark
python3 unified_benchmark.py
```

## Basic Usage

### A* - Optimal Grid-based Planning

```python
from astar_planner.astar_algorithm import AStarPlanner
import numpy as np

grid = np.zeros((50, 50), dtype=np.int8)
grid[20:30, 20:30] = 1  # Add obstacle

planner = AStarPlanner(allow_diagonal=True, heuristic='euclidean')
planner.set_grid(grid)
path = planner.plan(start=(5, 5), goal=(45, 45))

if path:
    stats = planner.get_statistics()
    print(f"Path: {len(path)} waypoints, Cost: {stats['path_cost']:.2f}")
```

### RRT - Fast Sampling-based Exploration

```python
from rrt_planner.rrt_algorithm import RRTPlanner

grid = np.zeros((50, 50), dtype=int)
grid[20:30, 20:30] = 1

planner = RRTPlanner(
    step_size=8.0,
    max_iterations=5000,
    goal_sample_rate=0.15,
    seed=42  # For reproducibility
)

path = planner.plan(grid, start=(5, 5), goal=(45, 45))
```

### RRT* - Optimal Sampling-based Planning

```python
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner

planner = RRTStarPlanner(
    step_size=10.0,
    max_iterations=5000,
    goal_sample_rate=0.1,
    search_radius=30.0,  # For rewiring optimization
    seed=42
)

path = planner.plan(grid, start=(5, 5), goal=(45, 45))
```

## Test Environments

Use pre-built environments for testing:

```python
from astar_planner.environments import (
    create_empty,
    create_simple_corridor,
    create_maze,
    create_cluttered,
    create_narrow_passages,
    create_u_shaped_trap
)

env = create_maze()
# env.grid, env.start, env.goal are available
```

## Algorithm Comparison

```python
from astar_planner.astar_algorithm import AStarPlanner
from rrt_planner.rrt_algorithm import RRTPlanner
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner
from astar_planner.environments import create_maze

env = create_maze()

# A* - Optimal, fast
astar = AStarPlanner(allow_diagonal=True)
astar.set_grid(env.grid)
path_astar = astar.plan(env.start, env.goal)
print(f"A*: {astar.get_statistics()['path_cost']:.2f} cost")

# RRT - Fast exploration, non-optimal
rrt = RRTPlanner(step_size=8.0, seed=42)
path_rrt = rrt.plan(env.grid, env.start, env.goal)
print(f"RRT: {len(path_rrt)} waypoints")

# RRT* - Optimal sampling, slower
rrt_star = RRTStarPlanner(step_size=10.0, search_radius=30.0, seed=42)
path_rrt_star = rrt_star.plan(env.grid, env.start, env.goal)
print(f"RRT*: {rrt_star.get_statistics()['rewire_count']} rewires")
```

## ROS2 Integration

```bash
# Launch planner node
ros2 run astar_planner astar_node

# Publish goal
ros2 topic pub /goal_pose geometry_msgs/PoseStamped "{
  header: {frame_id: 'map'},
  pose: {position: {x: 10.0, y: 10.0, z: 0.0}}
}" --once

# View path
ros2 topic echo /planned_path
```

## Visualization

```python
from astar_planner.visualization import PathPlanningVisualizer
import matplotlib.pyplot as plt

viz = PathPlanningVisualizer()
fig, ax = viz.visualize_path(env.grid, path, env.start, env.goal, "A* Path")
plt.savefig("path.png")
plt.show()
```

## Common Issues

**"Grid not set"** → Call `planner.set_grid(grid)` first  
**"Start/goal occupied"** → Ensure `grid[start] == 0` and `grid[goal] == 0`  
**No path found** → Check obstacles don't block all routes  

## When to Use Each Algorithm

- **A***: When you need the shortest path on grid maps (navigation, games)
- **RRT**: When you need fast exploration in complex/unknown spaces
- **RRT***: When path quality matters more than speed (robot manipulation, drone planning)

## Next Steps

- Run full demos: `python3 -m astar_planner.demo`
- Run benchmarks: `python3 unified_benchmark.py`
- Check results: [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md)
