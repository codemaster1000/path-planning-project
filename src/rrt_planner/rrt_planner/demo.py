"""
Demo script for RRT path planning.

This script demonstrates the RRT algorithm on various test environments
and generates visualizations of the results.
"""

import sys
import os

# Add astar_planner to path to access environments and visualization
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../astar_planner"))

from rrt_planner.rrt_algorithm import RRTPlanner
from astar_planner.environments import create_all_test_environments  # type: ignore
from astar_planner.visualization import PathPlanningVisualizer, visualize_grid_text  # type: ignore


def run_rrt_demo():
    """Run RRT on all test environments and visualize results."""
    print("=" * 70)
    print("RRT PATH PLANNING DEMO")
    print("=" * 70)
    print()

    # Create test environments
    environments = create_all_test_environments()

    # Initialize planner with reasonable parameters
    planner = RRTPlanner(
        step_size=8.0,
        max_iterations=5000,
        goal_sample_rate=0.15,
        goal_tolerance=5.0,
        seed=42,  # For reproducible results in demo
    )

    # Initialize visualizer
    visualizer = PathPlanningVisualizer()

    results = []

    for env in environments:
        print(f"\nTesting: {env.name}")
        print(f"Description: {env.description}")
        print(f"Grid size: {env.width}x{env.height}")
        print(f"Start: {env.start}, Goal: {env.goal}")

        # Plan path
        path = planner.plan(env.grid, env.start, env.goal)

        if path:
            stats = planner.get_statistics()

            # Calculate path cost
            path_cost = 0.0
            for i in range(len(path) - 1):
                dx = path[i + 1][0] - path[i][0]
                dy = path[i + 1][1] - path[i][1]
                path_cost += (dx * dx + dy * dy) ** 0.5

            print(f"✓ SUCCESS - Path found!")
            print(f"  Waypoints: {len(path)}")
            print(f"  Nodes explored: {stats['nodes_explored']}")
            print(f"  Tree size: {stats['tree_size']}")
            print(f"  Planning time: {stats['planning_time']:.4f}s")

            # Get tree edges for visualization
            tree_edges = planner.get_tree_edges()

            # Prepare statistics for visualization
            viz_stats = {
                "path_cost": path_cost,
                "planning_time": stats["planning_time"],
                "nodes_explored": stats["nodes_explored"],
                "tree_size": stats["tree_size"],
            }

            # Visualize with tree
            visualizer.visualize_path_with_tree(
                env.grid,
                path,
                tree_edges,
                env.start,
                env.goal,
                title=f"RRT: {env.name}",
                save_path=f"rrt_{env.name.lower().replace(' ', '_')}.png",
                statistics=viz_stats,
            )

            # Also print ASCII version
            visualize_grid_text(env.grid, path, env.start, env.goal)

            results.append(
                {
                    "environment": env.name,
                    "success": True,
                    "path_length": len(path),
                    "nodes_explored": stats["nodes_explored"],
                    "tree_size": stats["tree_size"],
                    "planning_time": stats["planning_time"],
                }
            )
        else:
            print(f"✗ FAILED - No path found")
            results.append({"environment": env.name, "success": False})

    # Print summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    successful = sum(1 for r in results if r["success"])
    print(f"Successful: {successful}/{len(results)}")
    print(f"\nDetailed Results:")
    for r in results:
        if r["success"]:
            print(
                f"  {r['environment']:20s}: ✓ "
                f"Path={r['path_length']:3d} waypoints, "
                f"Nodes={r['nodes_explored']:4d}, "
                f"Time={r['planning_time']:.4f}s"
            )
        else:
            print(f"  {r['environment']:20s}: ✗ Failed")

    print(f"\nVisualization images saved to current directory")
    print("=" * 70)


if __name__ == "__main__":
    run_rrt_demo()
