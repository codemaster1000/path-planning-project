# RRT Planner

RRT (Rapidly-exploring Random Tree) path planning implementation for ROS2 Humble.

## Overview

This package implements the RRT algorithm, a sampling-based path planning approach that rapidly explores the configuration space by growing a tree of random samples. RRT is particularly effective in complex environments and high-dimensional spaces.

### Key Features

- **Fast Exploration**: Quickly explores unknown spaces through random sampling
- **Probabilistically Complete**: Will find a solution if one exists given enough time
- **Handles Complex Environments**: Works well with narrow passages and cluttered spaces
- **Configurable Parameters**: Adjustable step size, goal bias, and iteration limits
- **ROS2 Integration**: Full ROS2 node for robot integration
- **Visualization**: Tree and path visualization for analysis

### Algorithm Characteristics

| Property | Value |
|----------|-------|
| Completeness | Probabilistically Complete |
| Optimality | Not Optimal |
| Time Complexity | O(n log n) average |
| Space Complexity | O(n) |
| Best Use Case | Complex/unknown environments |

## Installation

The package is part of the larger path planning workspace. Build with:

```bash
cd /home/nafees/path_plannning
source .venv/bin/activate
colcon build --packages-select rrt_planner
source install/setup.bash
```

## Usage

### Quick Start

Run a simple test:

```bash
python3 -m rrt_planner.quickstart
```

### Run Full Demo

Test RRT on all environments:

```bash
python3 -m rrt_planner.demo
```

### Run Benchmarks

Compare different RRT configurations:

```bash
python3 -m rrt_planner.benchmark
```

### Run Tests

Execute unit tests:

```bash
python3 -m rrt_planner.run_tests
```

### ROS2 Node

Run the ROS2 node:

```bash
ros2 run rrt_planner rrt_node
```

#### Parameters

- `step_size` (float, default: 10.0): Maximum distance to extend tree per iteration
- `max_iterations` (int, default: 5000): Maximum sampling iterations
- `goal_sample_rate` (float, default: 0.1): Probability of sampling goal (0-1)
- `goal_tolerance` (float, default: 5.0): Distance threshold for reaching goal
- `seed` (int, default: -1): Random seed for reproducibility (-1 for random)

#### Topics

**Subscribed:**
- `/map` (nav_msgs/OccupancyGrid): Environment map
- `/goal_pose` (geometry_msgs/PoseStamped): Goal position

**Published:**
- `/rrt_path` (nav_msgs/Path): Planned path
- `/rrt_tree` (visualization_msgs/MarkerArray): Tree visualization
- `/rrt_path_markers` (visualization_msgs/Marker): Path visualization

## Algorithm Details

### RRT Process

1. Initialize tree with start node
2. Sample random point (or goal with probability)
3. Find nearest node in tree
4. Extend tree toward sample
5. Check collision along extension
6. Add new node if collision-free
7. Check if goal reached
8. Repeat until goal found or max iterations

### Tuning Parameters

**Step Size:**
- Smaller: More detailed paths, slower
- Larger: Faster exploration, less precise

**Goal Sample Rate:**
- Lower (0.05-0.10): More exploration
- Higher (0.20-0.30): Faster convergence

**Max Iterations:**
- Adjust based on environment complexity
- Typical range: 1000-10000

## Python API

```python
from rrt_planner.rrt_algorithm import RRTPlanner
import numpy as np

# Create planner
planner = RRTPlanner(
    step_size=8.0,
    max_iterations=5000,
    goal_sample_rate=0.15,
    goal_tolerance=5.0,
    seed=42
)

# Create grid (0=free, 1=obstacle)
grid = np.zeros((50, 50), dtype=int)
grid[20:30, 20:30] = 1

# Plan path
path = planner.plan(grid, start=(5, 5), goal=(45, 45))

# Get statistics
stats = planner.get_statistics()
print(f"Nodes explored: {stats['nodes_explored']}")
print(f"Planning time: {stats['planning_time']:.4f}s")

# Get tree for visualization
tree_edges = planner.get_tree_edges()
```

## Performance

Typical performance on 100x100 grid environments:

| Environment | Success Rate | Avg Path Cost | Avg Nodes | Avg Time |
|-------------|--------------|---------------|-----------|----------|
| Empty       | 100%         | ~141          | ~200      | 0.01s    |
| Simple Corridor | 100%     | ~166          | ~400      | 0.02s    |
| Maze        | 95%+         | ~220          | ~1200     | 0.08s    |
| Cluttered   | 95%+         | ~180          | ~800      | 0.05s    |

*Note: RRT paths are not optimal - path costs will be higher than A**

## Comparison with Other Algorithms

### RRT vs A*

**RRT Advantages:**
- Faster in large/complex spaces
- Better for unknown environments
- Handles high dimensions well
- Good for narrow passages

**A* Advantages:**
- Optimal paths
- Deterministic results
- Better for simple environments
- More predictable behavior

### When to Use RRT

- Environment is complex or unknown
- Quick solution needed
- Path optimality not critical
- Exploring possibility of path existence

## Examples

See the demo script for comprehensive examples:

```bash
python3 -m rrt_planner.demo
```

This generates visualizations showing:
- RRT tree structure
- Solution path
- Start and goal positions
- Obstacles and free space

## Troubleshooting

**No path found:**
- Increase `max_iterations`
- Adjust `step_size` (try smaller or larger)
- Check that start/goal are valid
- Increase `goal_tolerance`

**Slow performance:**
- Reduce `max_iterations`
- Increase `step_size`
- Use higher `goal_sample_rate`

**Poor path quality:**
- This is expected - RRT is not optimal
- Consider using RRT* for better paths
- Post-process path with smoothing

## References

- LaValle, S. M. (1998). Rapidly-exploring random trees: A new tool for path planning.
- LaValle, S. M., & Kuffner, J. J. (2001). Randomized kinodynamic planning.

## License

MIT License

## Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/codemaster1000/path-planning-project/issues
- Documentation: https://github.com/codemaster1000/path-planning-project/wiki

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{rrt_planner_2026,
  author = {Nafees},
  title = {RRT Path Planning Package for ROS2},
  year = {2026},
  url = {https://github.com/codemaster1000/path-planning-project}
}
```
