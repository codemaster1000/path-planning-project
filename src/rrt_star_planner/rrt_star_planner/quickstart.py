"""
Quick start demonstration of RRT* algorithm.

This script provides a minimal example to verify the RRT* implementation works.
"""

import numpy as np
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner


def main():
    """Run a simple RRT* test."""
    print("=" * 60)
    print("RRT* QUICKSTART")
    print("=" * 60)
    print()

    # Create simple test environment
    print("Creating test environment (30x30 grid with obstacle)...")
    grid = np.zeros((30, 30), dtype=int)

    # Add rectangular obstacle
    grid[10:20, 10:20] = 1

    start = (2, 2)
    goal = (27, 27)

    print(f"Start: {start}")
    print(f"Goal: {goal}")
    print()

    # Create planner
    print("Initializing RRT* planner...")
    planner = RRTStarPlanner(
        step_size=5.0,
        max_iterations=2000,
        goal_sample_rate=0.15,
        goal_tolerance=3.0,
        search_radius=15.0,
        seed=42,
    )

    # Plan path
    print("Planning path...")
    path = planner.plan(grid, start, goal)

    if path:
        stats = planner.get_statistics()
        print("\n✓ SUCCESS!")
        print(f"Path found with {len(path)} waypoints")
        print(f"Nodes explored: {stats['nodes_explored']}")
        print(f"Tree size: {stats['tree_size']}")
        print(f"Rewiring operations: {stats['rewire_count']}")
        print(f"Planning time: {stats['planning_time']:.4f}s")
        print()
        print("Path preview:")
        print(f"  Start: {path[0]}")
        if len(path) > 2:
            print(f"  ...{len(path)-2} intermediate waypoints...")
        print(f"  Goal: {path[-1]}")
        print()

        # Simple ASCII visualization
        print("Visualization:")
        vis_grid = np.copy(grid)

        # Mark path
        for x, y in path:
            if 0 <= x < 30 and 0 <= y < 30:
                if (x, y) == start:
                    vis_grid[y, x] = 2  # Start
                elif (x, y) == goal:
                    vis_grid[y, x] = 3  # Goal
                else:
                    vis_grid[y, x] = 4  # Path

        # Print grid
        symbols = {0: "·", 1: "█", 2: "S", 3: "G", 4: "*"}
        for row in vis_grid:
            print("".join(symbols.get(cell, "?") for cell in row))

        print()
        print("Legend: S=Start, G=Goal, *=Path, █=Obstacle, ·=Free")
    else:
        print("\n✗ FAILED - No path found")

    print()
    print("=" * 60)


if __name__ == "__main__":
    main()
