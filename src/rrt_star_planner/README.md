# RRT* Planner

RRT* (Rapidly-exploring Random Tree Star) is an asymptotically optimal sampling-based path planning algorithm. It improves upon basic RRT by continuously optimizing the tree structure through rewiring operations.

## Features

- **Asymptotic Optimality**: Converges to optimal solution as iterations increase
- **Tree Rewiring**: Continuously improves path quality by reorganizing tree structure
- **Best Parent Selection**: Chooses optimal parent for new nodes within search radius
- **Cost Propagation**: Efficiently updates descendant costs after rewiring
- **Flexible Parameters**: Configurable search radius, step size, and sampling strategy

## Algorithm Overview

RRT* extends RRT with two key improvements:

1. **Best Parent Selection**: When adding a new node, RRT* searches within a radius for the parent that provides the lowest cost path from start
2. **Tree Rewiring**: After adding a node, RRT* checks if existing nearby nodes could achieve lower cost by routing through the new node

These mechanisms enable the tree to continuously optimize, eventually converging to the optimal path.

## Installation

Build the package using colcon:

```bash
cd /home/nafees/path_plannning
colcon build --packages-select rrt_star_planner
source install/setup.bash
```

## Quick Start

Run a simple test to verify the installation:

```bash
python3 src/rrt_star_planner/rrt_star_planner/quickstart.py
```

Or using the installed command:

```bash
rrt_star_quickstart
```

## Demonstrations

### Run All Demos

Test RRT* on 6 different environments:

```bash
python3 src/rrt_star_planner/rrt_star_planner/demo.py
```

Or:

```bash
rrt_star_demo
```

### Run Benchmark

Compare RRT* with A* and RRT:

```bash
python3 src/rrt_star_planner/rrt_star_planner/benchmark.py
```

Or:

```bash
rrt_star_benchmark
```

## ROS2 Usage

### Start the Node

```bash
ros2 run rrt_star_planner rrt_star_node
```

### With Custom Parameters

```bash
ros2 run rrt_star_planner rrt_star_node \
  --ros-args \
  -p step_size:=10.0 \
  -p max_iterations:=5000 \
  -p goal_sample_rate:=0.1 \
  -p search_radius:=30.0
```

### Topics

**Subscribed Topics:**
- `/map` (nav_msgs/OccupancyGrid) - Environment occupancy grid
- `/goal_pose` (geometry_msgs/PoseStamped) - Goal position

**Published Topics:**
- `/rrt_star_path` (nav_msgs/Path) - Computed path
- `/rrt_star_tree` (visualization_msgs/MarkerArray) - Exploration tree
- `/rrt_star_stats` (visualization_msgs/Marker) - Planning statistics

## Parameters

### Algorithm Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `step_size` | float | 10.0 | Maximum distance to extend tree in each iteration |
| `max_iterations` | int | 5000 | Maximum number of planning iterations |
| `goal_sample_rate` | float | 0.1 | Probability of sampling goal (0.0-1.0) |
| `goal_tolerance` | float | 5.0 | Distance threshold to consider goal reached |
| `search_radius` | float | 30.0 | Radius for finding nearby nodes (rewiring) |
| `seed` | int | -1 | Random seed (-1 for random) |

### Parameter Tuning Guidelines

**search_radius**: 
- Larger values → more rewiring → better path quality but slower
- Smaller values → less rewiring → faster but suboptimal paths
- Typical range: 20-40 for grid environments

**step_size**:
- Larger values → faster exploration but may miss narrow passages
- Smaller values → better resolution but slower convergence
- Should be smaller than gap widths

**max_iterations**:
- More iterations → better paths (up to optimum)
- RRT* improves path quality over time unlike RRT

## Testing

Run the test suite:

```bash
cd /home/nafees/path_plannning/src/rrt_star_planner
python3 run_tests.py
```

Or with pytest directly:

```bash
pytest test/test_rrt_star_algorithm.py -v
```

## Python API

### Basic Usage

```python
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner
import numpy as np

# Create grid (0=free, 1=obstacle)
grid = np.zeros((50, 50), dtype=int)
grid[20:30, 20:30] = 1  # Add obstacle

# Create planner
planner = RRTStarPlanner(
    step_size=10.0,
    max_iterations=5000,
    search_radius=30.0
)

# Plan path
start = (5, 5)
goal = (45, 45)
path = planner.plan(grid, start, goal)

if path:
    print(f"Path found with {len(path)} waypoints")
    
    # Get statistics
    stats = planner.get_statistics()
    print(f"Planning time: {stats['planning_time']:.3f}s")
    print(f"Nodes explored: {stats['nodes_explored']}")
    print(f"Rewiring operations: {stats['rewire_count']}")
```

### Access Tree Structure

```python
# After planning, access the tree
for node in planner.nodes:
    print(f"Node at {node.position}, cost: {node.cost:.2f}")
    if node.parent:
        print(f"  Parent: {node.parent.position}")
```

## Key Differences from RRT

| Feature | RRT | RRT* |
|---------|-----|------|
| Optimality | Not optimal | Asymptotically optimal |
| Parent selection | First collision-free | Lowest cost within radius |
| Tree structure | Fixed after creation | Continuously rewired |
| Path quality | Improves with goal bias | Improves with iterations |
| Computation | Faster | Slower due to rewiring |
| Use case | Quick exploration | When path quality matters |

## Performance Characteristics

**Strengths:**
- Produces high-quality paths that converge to optimal
- Works in high-dimensional spaces
- Handles complex environments
- Probabilistically complete

**Limitations:**
- Slower than basic RRT due to rewiring overhead
- Still slower than A* on grid-based problems
- Non-deterministic (random sampling)
- May take many iterations to reach near-optimal

## Example Statistics

Typical performance on a 50x50 grid with obstacles:

```
Planning Time: 0.234s
Nodes Explored: 847
Tree Size: 847
Rewiring Operations: 312
Rewires per Node: 0.37
Path Length: 23 waypoints
Path Cost: 57.89
```

## Visualization

The demo scripts generate visualizations showing:
- **Green line**: Final path
- **Light blue lines**: Exploration tree structure
- **Red square**: Start position
- **Blue circle**: Goal position
- **Black regions**: Obstacles
- **Statistics box**: Performance metrics

## References

1. Karaman, S., & Frazzoli, E. (2011). "Sampling-based algorithms for optimal motion planning." *The International Journal of Robotics Research*, 30(7), 846-894.

2. Karaman, S., & Frazzoli, E. (2010). "Incremental sampling-based algorithms for optimal motion planning." *Robotics Science and Systems*.

## License

MIT

## Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/codemaster1000/path-planning-project/issues
- Documentation: https://github.com/codemaster1000/path-planning-project/wiki

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{rrt_star_planner_2026,
  author = {Nafees},
  title = {RRT* Path Planning Package for ROS2},
  year = {2026},
  url = {https://github.com/codemaster1000/path-planning-project}
}
```
