# A* Path Planning Package

A comprehensive implementation of the A* (A-star) path planning algorithm for ROS2 Humble.

## Overview

This package provides a complete A* path planning solution with:
- **Optimal pathfinding** guaranteed to find the shortest path if one exists
- **Multiple heuristic options** (Euclidean, Manhattan, Octile)
- **Flexible connectivity** (4-way or 8-way movement)
- **ROS2 integration** for real-world robotics applications
- **Comprehensive testing** with pytest suite
- **Benchmarking framework** for performance analysis
- **Visualization tools** for path analysis

## Algorithm Description

A* is a graph traversal and pathfinding algorithm that uses both:
- **g(n)**: Actual cost from start to node n
- **h(n)**: Heuristic estimated cost from n to goal
- **f(n) = g(n) + h(n)**: Total estimated cost

The algorithm maintains an open list (priority queue) of nodes to explore and a closed set of already explored nodes. At each step, it expands the node with the lowest f-cost.

### Mathematical Foundation

For a node n:
```
f(n) = g(n) + h(n)
```

Where:
- g(n) is the actual shortest distance from start to n
- h(n) is the heuristic estimate from n to goal

**Admissibility**: A* guarantees optimality when h(n) is admissible (never overestimates the true cost).

### Heuristics

1. **Euclidean Distance** (default):
   ```
   h(n) = sqrt((x_goal - x_n)² + (y_goal - y_n)²)
   ```
   - Best for environments allowing any-angle movement
   - Admissible for 8-way movement

2. **Manhattan Distance**:
   ```
   h(n) = |x_goal - x_n| + |y_goal - y_n|
   ```
   - Best for 4-way grid movement
   - Admissible and consistent

3. **Octile Distance**:
   ```
   h(n) = D × (dx + dy) + (D2 - 2D) × min(dx, dy)
   where D = 1, D2 = sqrt(2)
   ```
   - Optimal for 8-way movement with diagonal cost sqrt(2)
   - More accurate than Manhattan for diagonal movement

## Features

### Core Algorithm
- Grid-based search on 2D occupancy grids
- Guaranteed optimal path (with admissible heuristic)
- Fast performance with good heuristics
- Configurable connectivity (4-way or 8-way)

### ROS2 Integration
- Subscribes to occupancy grid maps (`nav_msgs/OccupancyGrid`)
- Accepts goal poses (`geometry_msgs/PoseStamped`)
- Publishes planned paths (`nav_msgs/Path`)
- Publishes visualization markers for RViz

### Performance Metrics
- Path length (number of waypoints)
- Path cost (actual distance traveled)
- Computation time
- Nodes explored (search efficiency)
- Memory usage

## Installation

### Prerequisites
- ROS2 Humble
- Python 3.10+
- NumPy
- Matplotlib (for visualization)
- pytest (for testing)

### Build Instructions

```bash
# Navigate to workspace
cd ~/path_plannning

# Install Python dependencies
pip3 install numpy matplotlib pytest

# Build the package
colcon build --packages-select astar_planner

# Source the workspace
source install/setup.bash
```

## Usage

### As a Python Library

```python
from astar_planner.astar_algorithm import AStarPlanner
from astar_planner.environments import create_simple_corridor

# Create environment
env = create_simple_corridor()

# Create planner
planner = AStarPlanner(allow_diagonal=True, heuristic='euclidean')
planner.set_grid(env.grid)

# Plan path
path = planner.plan(env.start, env.goal)

if path:
    print(f"Path found with {len(path)} waypoints")
    stats = planner.get_statistics()
    print(f"Computation time: {stats['computation_time']:.4f}s")
    print(f"Path cost: {stats['path_cost']:.2f}")
else:
    print("No path found")
```

### As a ROS2 Node

```bash
# Launch the A* planner node
ros2 run astar_planner astar_node

# In another terminal, publish a map
ros2 topic pub /map nav_msgs/OccupancyGrid ...

# Set current pose
ros2 topic pub /current_pose geometry_msgs/PoseStamped ...

# Publish a goal
ros2 topic pub /goal_pose geometry_msgs/PoseStamped ...

# View the planned path
ros2 topic echo /planned_path
```

### With Custom Parameters

```bash
ros2 run astar_planner astar_node \
  --ros-args \
  -p allow_diagonal:=true \
  -p heuristic:=octile \
  -p map_frame:=map \
  -p resolution:=0.05
```

## Testing

### Run Unit Tests

```bash
# Run all tests
cd ~/path_plannning/src/astar_planner
pytest test/ -v

# Run specific test file
pytest test/test_astar_algorithm.py -v

# Run with coverage
pytest test/ --cov=astar_planner --cov-report=html
```

### Test Individual Components

```bash
# Test algorithm
python3 -m astar_planner.astar_algorithm

# Test environments
python3 -m astar_planner.environments

# Test visualization
python3 -m astar_planner.visualization
```

## Benchmarking

Run comprehensive benchmarks to compare different configurations:

```python
from astar_planner.benchmark import PathPlanningBenchmark

# Create benchmark
benchmark = PathPlanningBenchmark()

# Register algorithm variants
benchmark.register_algorithm("A* (Euclidean, 8-way)", 
    lambda: AStarPlanner(True, 'euclidean'))
benchmark.register_algorithm("A* (Manhattan, 4-way)", 
    lambda: AStarPlanner(False, 'manhattan'))

# Add test environments
benchmark.add_all_standard_environments()

# Run benchmark
benchmark.run_benchmark(num_runs=3, verbose=True)

# Generate reports
benchmark.print_summary()
benchmark.generate_comparison_report('report.md')
benchmark.visualize_results('plots/')
```

Or run the included benchmark script:

```bash
python3 -m astar_planner.benchmark
```

## Visualization

### Visualize Paths

```python
from astar_planner.visualization import PathPlanningVisualizer
import matplotlib.pyplot as plt

viz = PathPlanningVisualizer()

# Visualize environment
fig, ax = viz.visualize_environment(grid, start, goal, "Environment")
plt.show()

# Visualize path
fig, ax = viz.visualize_path(grid, path, start, goal, "A* Path")
plt.show()

# Compare multiple algorithms
paths = {
    'A* Euclidean': path1,
    'A* Manhattan': path2,
}
fig, ax = viz.compare_paths(grid, paths, start, goal)
plt.show()
```

### ASCII Visualization

```python
from astar_planner.visualization import visualize_grid_text

visualize_grid_text(grid, path, start, goal)
```

## Test Environments

The package includes several test environments of increasing complexity:

1. **Empty**: Straight-line path, tests basic functionality
2. **Simple Corridor**: Few obstacles, tests basic avoidance
3. **Maze**: Multiple paths, tests global planning quality
4. **Cluttered**: Random obstacles, tests robustness
5. **Narrow Passages**: Tight spaces, tests precision
6. **U-Shaped Trap**: Bug trap, tests ability to backtrack

Access environments:

```python
from astar_planner.environments import create_all_test_environments

envs = create_all_test_environments()
for env in envs:
    print(f"{env.name}: {env.description}")
```

## Performance Characteristics

### Strengths
- ✓ **Optimal**: Guaranteed shortest path (with admissible heuristic)
- ✓ **Complete**: Always finds path if one exists
- ✓ **Fast**: Efficient with good heuristic
- ✓ **Predictable**: Deterministic results
- ✓ **Well-understood**: Proven algorithm

### Limitations
- ✗ **Memory**: Stores all explored nodes
- ✗ **Grid-based**: Limited to grid representation
- ✗ **Static**: Assumes static environment
- ✗ **Dimensionality**: Slower in high dimensions

### Complexity
- **Time**: O(b^d) where b is branching factor, d is depth
- **Space**: O(b^d) for storing open/closed lists
- **With good heuristic**: Often much better in practice

## When to Use A*

**Use A* when:**
- Need optimal (shortest) path
- Environment is grid-based
- Environment is mostly static
- Memory is not severely constrained
- Need deterministic results

**Consider alternatives when:**
- Optimality not required (use RRT for speed)
- High-dimensional space (use sampling-based methods)
- Dynamic environment (use reactive methods)
- Memory very constrained (use greedy best-first)

## API Reference

### AStarPlanner

```python
class AStarPlanner(allow_diagonal=True, heuristic='euclidean')
```

**Parameters:**
- `allow_diagonal` (bool): Enable 8-way connectivity
- `heuristic` (str): Heuristic function ('euclidean', 'manhattan', 'octile')

**Methods:**
- `set_grid(grid)`: Set occupancy grid
- `plan(start, goal)`: Find path from start to goal
- `get_statistics()`: Get performance metrics

### Node

```python
class Node(x, y, g=0, h=0, parent=None)
```

Represents a node in the search tree.

## Examples

See [examples directory](examples/) for complete examples:
- `basic_usage.py`: Simple path planning
- `ros2_integration.py`: ROS2 node usage
- `benchmark_comparison.py`: Algorithm comparison
- `visualization_demo.py`: Visualization examples

## Contributing

Contributions welcome! Areas for improvement:
- Additional heuristics
- Memory optimization
- Dynamic replanning
- 3D grid support
- Additional test environments

## License

MIT License - see LICENSE file for details

## References

1. Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). "A Formal Basis for the Heuristic Determination of Minimum Cost Paths". IEEE Transactions on Systems Science and Cybernetics.

2. LaValle, S. M. (2006). "Planning Algorithms". Cambridge University Press.

## Support

For issues, questions, or contributions:
- GitHub Issues: https://github.com/codemaster1000/path-planning-project/issues
- Documentation: https://github.com/codemaster1000/path-planning-project/wiki

## Citation

If you use this implementation in your research, please cite:

```bibtex
@software{astar_planner_2026,
  author = {Nafees},
  title = {A* Path Planning Package for ROS2},
  year = {2026},
  url = {https://github.com/codemaster1000/path-planning-project}
}
```
