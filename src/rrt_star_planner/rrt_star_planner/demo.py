"""
RRT* Algorithm Demonstration.

This script demonstrates the RRT* algorithm on various test environments,
showing path finding with tree optimization through rewiring.
"""

import sys
import os
import numpy as np

# Add astar_planner to path for shared resources
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../astar_planner"))

from astar_planner.environments import create_all_test_environments  # type: ignore
from astar_planner.visualization import PathPlanningVisualizer, visualize_grid_text  # type: ignore
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner


def calculate_path_cost(path):
    """Calculate total path cost."""
    if not path or len(path) < 2:
        return 0.0

    cost = 0.0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        cost += np.sqrt(dx**2 + dy**2)
    return cost


def main():
    """Run all demonstrations."""
    print("RRT* PATH PLANNING DEMONSTRATION")
    print("=" * 70)
    print("This demo shows RRT* on various environments.")
    print("RRT* optimizes paths through rewiring as the tree grows.")
    print("=" * 70)
    print()

    # Get all test environments
    environments = create_all_test_environments()

    # Initialize planner
    planner = RRTStarPlanner(
        step_size=8.0,
        max_iterations=5000,
        goal_sample_rate=0.15,
        goal_tolerance=5.0,
        search_radius=25.0,
        seed=42,  # For reproducible results
    )

    # Initialize visualizer
    visualizer = PathPlanningVisualizer()

    results = []

    for env in environments:
        print(f"\n{'='*70}")
        print(f"Environment: {env.name}")
        print(f"{'='*70}")
        print(f"Description: {env.description}")
        print(f"Grid size: {env.width}x{env.height}")
        print(f"Start: {env.start}")
        print(f"Goal: {env.goal}")
        print()

        # Plan path
        print("Planning path with RRT*...")
        path = planner.plan(env.grid, env.start, env.goal)

        if path:
            # Get statistics
            stats = planner.get_statistics()
            path_cost = calculate_path_cost(path)

            print(f"✓ Path found!")
            print(f"  Path length: {len(path)} waypoints")
            print(f"  Path cost: {path_cost:.2f}")
            print(f"  Nodes explored: {stats['nodes_explored']}")
            print(f"  Tree size: {stats['tree_size']}")
            print(f"  Rewiring operations: {stats['rewire_count']}")
            print(f"  Planning time: {stats['planning_time']:.4f}s")
            if stats["tree_size"] > 0:
                print(
                    f"  Rewires per node: {stats['rewire_count']/stats['tree_size']:.2f}"
                )

            # Prepare visualization statistics
            viz_stats = {
                "path_cost": path_cost,
                "planning_time": stats["planning_time"],
                "nodes_explored": stats["nodes_explored"],
                "tree_size": stats["tree_size"],
                "rewire_count": stats["rewire_count"],
            }

            # Get tree edges for visualization
            tree_edges = [
                (
                    (node.parent.position[0], node.parent.position[1]),
                    (node.position[0], node.position[1]),
                )
                for node in planner.tree
                if node.parent is not None
            ]

            # Visualize with tree
            visualizer.visualize_path_with_tree(
                env.grid,
                path,
                tree_edges,
                env.start,
                env.goal,
                title=f"RRT* Path Planning - {env.name}",
                save_path=f"rrt_star_{env.name.lower().replace(' ', '_')}.png",
                statistics=viz_stats,
            )

            # Text visualization
            print("\nText visualization:")
            visualize_grid_text(env.grid, path, env.start, env.goal)

            results.append((env.name, True))
        else:
            print("✗ No path found")

            # Still show the tree
            tree_edges = [
                (
                    (node.parent.position[0], node.parent.position[1]),
                    (node.position[0], node.position[1]),
                )
                for node in planner.tree
                if node.parent is not None
            ]

            visualizer.visualize_path_with_tree(
                env.grid,
                [],
                tree_edges,
                env.start,
                env.goal,
                title=f"RRT* Path Planning - {env.name} (Failed)",
            )

            results.append((env.name, False))

    # Summary
    print(f"\n{'='*70}")
    print("DEMONSTRATION SUMMARY")
    print(f"{'='*70}")

    for env_name, success in results:
        status = "✓ SUCCESS" if success else "✗ FAILED"
        print(f"{env_name:.<50} {status}")

    success_count = sum(1 for _, s in results if s)
    print(
        f"\nSuccess rate: {success_count}/{len(results)} "
        f"({100*success_count/len(results):.1f}%)"
    )
    print()

    print("Note: RRT* finds asymptotically optimal paths through rewiring.")
    print("The tree is continuously optimized as new nodes are added.")
    print("This results in better path quality compared to basic RRT.")


if __name__ == "__main__":
    main()
