# Advanced Path Planning Algorithms

ROS2 implementation and comparison of three path planning algorithms.

## Quick Start

```bash
# Build
colcon build && source install/setup.bash

# Test individual algorithms
python3 -m astar_planner.quickstart
python3 -m rrt_planner.quickstart
python3 -m rrt_star_planner.quickstart

# Run unified benchmark (compares all 3 algorithms)
python3 unified_benchmark.py
```

## Algorithm Comparison

| Algorithm | Type | Optimal | Speed | Best For |
|-----------|------|---------|-------|----------|
| **A*** | Grid-based | Yes | 1-3ms | Known maps, shortest path needed |
| **RRT** | Sampling | No | 10-100ms | Fast exploration, complex spaces |
| **RRT*** | Sampling | Asymptotic | 100-500ms | Quality paths, continuous spaces |

## Usage

```python
# A* - Optimal paths
from astar_planner.astar_algorithm import AStarPlanner
planner = AStarPlanner(allow_diagonal=True)
path = planner.plan(start, goal)

# RRT - Fast exploration
from rrt_planner.rrt_algorithm import RRTPlanner
planner = RRTPlanner(step_size=10.0, goal_sample_rate=0.1)
path = planner.plan(grid, start, goal)

# RRT* - Optimal sampling
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner
planner = RRTStarPlanner(step_size=10.0, search_radius=30.0)
path = planner.plan(grid, start, goal)
```

## Benchmark Results

Comprehensive comparison on 6 test environments (empty, corridor, maze, cluttered, narrow passages, trap):

- **A***: 100% success, optimal paths, fastest computation
- **RRT**: ~95% success, non-optimal paths, fast exploration  
- **RRT***: ~95% success, near-optimal paths (90-95%), continuous optimization

See [BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md) for detailed analysis.

## Project Structure

```
path_plannning/
├── src/
│   ├── astar_planner/          # A* implementation (2,591 LOC)
│   ├── rrt_planner/            # RRT implementation (2,500 LOC)
│   └── rrt_star_planner/       # RRT* implementation (2,800 LOC)
├── unified_benchmark.py        # Multi-algorithm comparison
├── README.md                   # This file
└── GETTING_STARTED.md          # Tutorial
```

## Requirements

- ROS2 Humble
- Python 3.10+
- NumPy, Matplotlib

## Documentation

- [Getting Started](GETTING_STARTED.md) - Installation and usage tutorial
- [Benchmark Results](BENCHMARK_RESULTS.md) - Detailed performance analysis
