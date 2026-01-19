#!/usr/bin/env python3
"""
A* Path Planning Demo

This script demonstrates the A* algorithm on various test environments
and generates visualizations.
"""

import sys
import matplotlib.pyplot as plt
from astar_planner.astar_algorithm import AStarPlanner
from astar_planner.environments import create_all_test_environments
from astar_planner.visualization import PathPlanningVisualizer


def main():
    print("=" * 70)
    print(" A* Path Planning Algorithm Demo".center(70))
    print("=" * 70)
    print()

    # Create visualizer
    viz = PathPlanningVisualizer(figsize=(8, 8))

    # Create planner
    planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")

    # Get all test environments
    environments = create_all_test_environments()

    print(f"Testing A* on {len(environments)} environments:\n")

    for i, env in enumerate(environments, 1):
        print(f"{i}. {env.name}")
        print(f"   Size: {env.width}x{env.height}")
        print(f"   Description: {env.description}")
        print(f"   Start: {env.start}, Goal: {env.goal}")

        # Set grid and plan
        planner.set_grid(env.grid)
        path = planner.plan(env.start, env.goal)

        if path:
            stats = planner.get_statistics()
            print(f"   ✓ SUCCESS")
            print(f"     - Path length: {stats['path_length']} waypoints")
            print(f"     - Path cost: {stats['path_cost']:.2f}")
            print(f"     - Computation time: {stats['computation_time']:.4f}s")
            print(f"     - Nodes explored: {stats['nodes_explored']}")

            # Visualize
            fig, ax = viz.visualize_path(
                env.grid, path, env.start, env.goal, f"{env.name} - A* Path"
            )

            # Add statistics text
            stats_text = (
                f"Path Length: {stats['path_length']} waypoints\n"
                f"Path Cost: {stats['path_cost']:.2f}\n"
                f"Time: {stats['computation_time']:.4f}s\n"
                f"Nodes Explored: {stats['nodes_explored']}"
            )
            ax.text(
                0.02,
                0.98,
                stats_text,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
                fontsize=9,
            )

            plt.savefig(
                f'demo_{i}_{env.name.replace(" ", "_").lower()}.png',
                dpi=150,
                bbox_inches="tight",
            )
            plt.show()
        else:
            print(f"   ✗ FAILED - No path found")

        print()

    print("=" * 70)
    print("Demo complete! Visualizations saved to current directory.")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
