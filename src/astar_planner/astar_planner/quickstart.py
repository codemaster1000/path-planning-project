"""
Quick start script to test A* planner.
"""

from astar_planner.astar_algorithm import AStarPlanner
from astar_planner.environments import create_simple_corridor
from astar_planner.visualization import visualize_grid_text


def main():
    print("\n" + "=" * 60)
    print(" Quick Start - A* Path Planner".center(60))
    print("=" * 60 + "\n")

    # Create a simple test environment
    print("Creating test environment: Simple Corridor")
    env = create_simple_corridor()
    print(f"  Grid size: {env.width}x{env.height}")
    print(f"  Start: {env.start}")
    print(f"  Goal: {env.goal}\n")

    # Create and configure planner
    print("Initializing A* planner...")
    planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
    planner.set_grid(env.grid)
    print("  Configuration:")
    print("    - Diagonal movement: Enabled")
    print("    - Heuristic: Euclidean distance\n")

    # Plan path
    print("Planning path...")
    path = planner.plan(env.start, env.goal)

    if path:
        stats = planner.get_statistics()
        print("✓ Path found!\n")
        print("Statistics:")
        print(f"  - Path length: {stats['path_length']} waypoints")
        print(f"  - Path cost: {stats['path_cost']:.2f} units")
        print(f"  - Computation time: {stats['computation_time']:.4f} seconds")
        print(f"  - Nodes explored: {stats['nodes_explored']}")

        print("\nASCII Visualization:")
        print("  S = Start, G = Goal, · = Path, █ = Obstacle, (space) = Free\n")
        visualize_grid_text(env.grid, path, env.start, env.goal)

        print("\n✓ Success! The planner is working correctly.")
        print("\nNext steps:")
        print("  1. Run the full demo: python3 -m astar_planner.demo")
        print("  2. Run benchmarks: python3 -m astar_planner.benchmark")
        print("  3. Run unit tests: pytest test/")
        print("  4. See README.md for more examples\n")
    else:
        print("✗ No path found")
        print("This might indicate an issue with the environment setup.\n")

    print("=" * 60)


if __name__ == "__main__":
    main()
