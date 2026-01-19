"""
Unified Benchmark: Compare A*, RRT, and RRT* Path Planning Algorithms

This script runs comprehensive benchmarks comparing all three algorithms
on the same test environments and generates detailed analysis.
"""

import sys
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict
from pathlib import Path

# Add planners to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src/astar_planner"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src/rrt_planner"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src/rrt_star_planner"))

from astar_planner.environments import create_all_test_environments  # type: ignore
from astar_planner.astar_algorithm import AStarPlanner  # type: ignore
from astar_planner.visualization import PathPlanningVisualizer  # type: ignore
from rrt_planner.rrt_algorithm import RRTPlanner  # type: ignore
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner  # type: ignore


def calculate_path_cost(path: List[Tuple[int, int]]) -> float:
    """Calculate Euclidean path cost."""
    if not path or len(path) < 2:
        return 0.0

    cost = 0.0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        cost += np.sqrt(dx**2 + dy**2)
    return cost


def run_single_test(planner, grid, start, goal, algorithm_name):
    """Run a single planning test."""
    try:
        # A* needs grid in constructor, others need it in plan()
        if algorithm_name == "A*":
            path = planner.plan(start, goal)
        else:
            path = planner.plan(grid, start, goal)

        if path:
            stats = planner.get_statistics()
            # A* uses 'computation_time', others use 'planning_time'
            planning_time = stats.get("planning_time", stats.get("computation_time", 0))
            return {
                "success": True,
                "path": path,
                "path_cost": calculate_path_cost(path),
                "path_length": len(path),
                "planning_time": planning_time,
                "nodes_explored": stats["nodes_explored"],
                "tree_size": stats.get("tree_size", stats["nodes_explored"]),
                "rewire_count": stats.get("rewire_count", 0),
            }
        else:
            return {
                "success": False,
                "path": None,
                "path_cost": float("inf"),
                "path_length": 0,
                "planning_time": 0,
                "nodes_explored": 0,
                "tree_size": 0,
                "rewire_count": 0,
            }
    except Exception as e:
        print(f"  ERROR in {algorithm_name}: {str(e)}")
        return {
            "success": False,
            "path": None,
            "path_cost": float("inf"),
            "path_length": 0,
            "planning_time": 0,
            "nodes_explored": 0,
            "tree_size": 0,
            "rewire_count": 0,
        }


def benchmark_environment(env, num_runs=5):
    """Benchmark all algorithms on a single environment."""
    print(f"\n{'='*70}")
    print(f"Environment: {env.name}")
    print(f"{'='*70}")
    print(f"Grid: {env.width}x{env.height}")
    print(f"Start: {env.start}, Goal: {env.goal}")
    print(f"Runs per algorithm: {num_runs}")
    print()

    results = {
        "environment": env.name,
        "grid_size": (env.width, env.height),
        "algorithms": {},
    }

    # Benchmark A*
    print("Testing A* (Optimal Grid-Based)...")
    astar_results = []
    for run in range(num_runs):
        planner = AStarPlanner(heuristic="euclidean")
        planner.set_grid(env.grid)  # Set grid before planning
        result = run_single_test(planner, env.grid, env.start, env.goal, "A*")
        astar_results.append(result)

    successes = sum(1 for r in astar_results if r["success"])
    if successes > 0:
        successful = [r for r in astar_results if r["success"]]
        results["algorithms"]["A*"] = {
            "success_rate": successes / num_runs,
            "avg_cost": np.mean([r["path_cost"] for r in successful]),
            "std_cost": np.std([r["path_cost"] for r in successful]),
            "avg_time": np.mean([r["planning_time"] for r in successful]),
            "std_time": np.std([r["planning_time"] for r in successful]),
            "avg_nodes": np.mean([r["nodes_explored"] for r in successful]),
            "avg_path_length": np.mean([r["path_length"] for r in successful]),
            "sample_path": successful[0]["path"],
        }
        print(
            f"  ✓ {successes}/{num_runs} success | "
            f"Cost: {results['algorithms']['A*']['avg_cost']:.2f} | "
            f"Time: {results['algorithms']['A*']['avg_time']:.4f}s"
        )
    else:
        results["algorithms"]["A*"] = {"success_rate": 0}
        print(f"  ✗ 0/{num_runs} success")

    # Benchmark RRT
    print("\nTesting RRT (Fast Exploration)...")
    rrt_results = []
    for run in range(num_runs):
        planner = RRTPlanner(
            step_size=8.0,
            max_iterations=5000,
            goal_sample_rate=0.15,
            goal_tolerance=5.0,
            seed=run,
        )
        result = run_single_test(planner, env.grid, env.start, env.goal, "RRT")
        rrt_results.append(result)

    successes = sum(1 for r in rrt_results if r["success"])
    if successes > 0:
        successful = [r for r in rrt_results if r["success"]]
        results["algorithms"]["RRT"] = {
            "success_rate": successes / num_runs,
            "avg_cost": np.mean([r["path_cost"] for r in successful]),
            "std_cost": np.std([r["path_cost"] for r in successful]),
            "avg_time": np.mean([r["planning_time"] for r in successful]),
            "std_time": np.std([r["planning_time"] for r in successful]),
            "avg_nodes": np.mean([r["nodes_explored"] for r in successful]),
            "avg_path_length": np.mean([r["path_length"] for r in successful]),
            "sample_path": successful[0]["path"],
        }
        print(
            f"  ✓ {successes}/{num_runs} success | "
            f"Cost: {results['algorithms']['RRT']['avg_cost']:.2f} | "
            f"Time: {results['algorithms']['RRT']['avg_time']:.4f}s"
        )
    else:
        results["algorithms"]["RRT"] = {"success_rate": 0}
        print(f"  ✗ 0/{num_runs} success")

    # Benchmark RRT*
    print("\nTesting RRT* (Optimal Sampling-Based)...")
    rrt_star_results = []
    for run in range(num_runs):
        planner = RRTStarPlanner(
            step_size=8.0,
            max_iterations=5000,
            goal_sample_rate=0.15,
            goal_tolerance=5.0,
            search_radius=25.0,
            seed=run,
        )
        result = run_single_test(planner, env.grid, env.start, env.goal, "RRT*")
        rrt_star_results.append(result)

    successes = sum(1 for r in rrt_star_results if r["success"])
    if successes > 0:
        successful = [r for r in rrt_star_results if r["success"]]
        results["algorithms"]["RRT*"] = {
            "success_rate": successes / num_runs,
            "avg_cost": np.mean([r["path_cost"] for r in successful]),
            "std_cost": np.std([r["path_cost"] for r in successful]),
            "avg_time": np.mean([r["planning_time"] for r in successful]),
            "std_time": np.std([r["planning_time"] for r in successful]),
            "avg_nodes": np.mean([r["nodes_explored"] for r in successful]),
            "avg_path_length": np.mean([r["path_length"] for r in successful]),
            "avg_rewires": np.mean([r["rewire_count"] for r in successful]),
            "sample_path": successful[0]["path"],
        }
        print(
            f"  ✓ {successes}/{num_runs} success | "
            f"Cost: {results['algorithms']['RRT*']['avg_cost']:.2f} | "
            f"Time: {results['algorithms']['RRT*']['avg_time']:.4f}s | "
            f"Rewires: {results['algorithms']['RRT*']['avg_rewires']:.0f}"
        )
    else:
        results["algorithms"]["RRT*"] = {"success_rate": 0}
        print(f"  ✗ 0/{num_runs} success")

    return results


def create_comparison_visualization(env, all_results):
    """Create side-by-side path comparison visualization."""
    fig, ax = plt.subplots(figsize=(12, 8))

    # Display grid
    from matplotlib.colors import ListedColormap

    ax.imshow(
        env.grid, cmap=ListedColormap(["white", "gray"]), origin="lower", alpha=0.8
    )

    # Plot paths for each algorithm
    colors = {"A*": "blue", "RRT": "green", "RRT*": "red"}

    for alg_name in ["A*", "RRT", "RRT*"]:
        if alg_name in all_results["algorithms"]:
            alg_data = all_results["algorithms"][alg_name]
            if alg_data["success_rate"] > 0 and "sample_path" in alg_data:
                path = alg_data["sample_path"]
                if path:
                    path_x = [p[0] for p in path]
                    path_y = [p[1] for p in path]
                    cost = alg_data["avg_cost"]
                    ax.plot(
                        path_x,
                        path_y,
                        "-",
                        color=colors[alg_name],
                        linewidth=2.5,
                        label=f"{alg_name} (cost: {cost:.1f})",
                        alpha=0.8,
                    )

    # Mark start and goal
    ax.plot(
        env.start[0],
        env.start[1],
        "go",
        markersize=15,
        label="Start",
        markeredgecolor="black",
        markeredgewidth=2,
        zorder=12,
    )
    ax.plot(
        env.goal[0],
        env.goal[1],
        "r*",
        markersize=20,
        label="Goal",
        markeredgecolor="black",
        markeredgewidth=2,
        zorder=12,
    )

    ax.set_title(f"Path Comparison - {env.name}", fontsize=16, fontweight="bold")
    ax.set_xlabel("X", fontsize=12)
    ax.set_ylabel("Y", fontsize=12)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    filename = f"comparison_{env.name.lower().replace(' ', '_')}.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"  Saved comparison visualization: {filename}")
    plt.close()


def create_summary_charts(all_results):
    """Create summary comparison charts."""

    # Prepare data
    env_names = [r["environment"] for r in all_results]
    algorithms = ["A*", "RRT", "RRT*"]

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Success Rate Comparison
    ax = axes[0, 0]
    success_rates = {alg: [] for alg in algorithms}
    for result in all_results:
        for alg in algorithms:
            if alg in result["algorithms"]:
                success_rates[alg].append(
                    result["algorithms"][alg]["success_rate"] * 100
                )
            else:
                success_rates[alg].append(0)

    x = np.arange(len(env_names))
    width = 0.25
    for i, alg in enumerate(algorithms):
        ax.bar(x + i * width, success_rates[alg], width, label=alg, alpha=0.8)

    ax.set_ylabel("Success Rate (%)", fontsize=12, fontweight="bold")
    ax.set_title("Success Rate Comparison", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(env_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_ylim([0, 105])

    # 2. Average Path Cost Comparison
    ax = axes[0, 1]
    costs = {alg: [] for alg in algorithms}
    for result in all_results:
        for alg in algorithms:
            if (
                alg in result["algorithms"]
                and result["algorithms"][alg]["success_rate"] > 0
            ):
                costs[alg].append(result["algorithms"][alg]["avg_cost"])
            else:
                costs[alg].append(0)

    for i, alg in enumerate(algorithms):
        ax.bar(x + i * width, costs[alg], width, label=alg, alpha=0.8)

    ax.set_ylabel("Average Path Cost", fontsize=12, fontweight="bold")
    ax.set_title(
        "Path Quality Comparison (Lower is Better)", fontsize=14, fontweight="bold"
    )
    ax.set_xticks(x + width)
    ax.set_xticklabels(env_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # 3. Average Planning Time Comparison
    ax = axes[1, 0]
    times = {alg: [] for alg in algorithms}
    for result in all_results:
        for alg in algorithms:
            if (
                alg in result["algorithms"]
                and result["algorithms"][alg]["success_rate"] > 0
            ):
                times[alg].append(
                    result["algorithms"][alg]["avg_time"] * 1000
                )  # Convert to ms
            else:
                times[alg].append(0)

    for i, alg in enumerate(algorithms):
        ax.bar(x + i * width, times[alg], width, label=alg, alpha=0.8)

    ax.set_ylabel("Planning Time (ms)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Computation Speed Comparison (Lower is Better)", fontsize=14, fontweight="bold"
    )
    ax.set_xticks(x + width)
    ax.set_xticklabels(env_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    # 4. Time vs Quality Scatter Plot
    ax = axes[1, 1]
    colors_map = {"A*": "blue", "RRT": "green", "RRT*": "red"}
    markers = {"A*": "o", "RRT": "s", "RRT*": "^"}

    for result in all_results:
        for alg in algorithms:
            if (
                alg in result["algorithms"]
                and result["algorithms"][alg]["success_rate"] > 0
            ):
                data = result["algorithms"][alg]
                ax.scatter(
                    data["avg_time"] * 1000,
                    data["avg_cost"],
                    s=200,
                    alpha=0.6,
                    c=colors_map[alg],
                    marker=markers[alg],
                    edgecolors="black",
                    linewidth=2,
                    label=alg if result == all_results[0] else "",
                )

    ax.set_xlabel("Planning Time (ms)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Path Cost", fontsize=12, fontweight="bold")
    ax.set_title("Speed vs Quality Trade-off", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("unified_benchmark_summary.png", dpi=150, bbox_inches="tight")
    print("\n✓ Saved summary charts: unified_benchmark_summary.png")
    plt.show()


def print_summary_table(all_results):
    """Print comprehensive summary table."""
    print("\n" + "=" * 90)
    print("COMPREHENSIVE BENCHMARK SUMMARY")
    print("=" * 90)

    for result in all_results:
        print(
            f"\n{result['environment']} ({result['grid_size'][0]}x{result['grid_size'][1]})"
        )
        print("-" * 90)
        print(
            f"{'Algorithm':<12} {'Success':>8} {'Avg Cost':>12} {'Avg Time':>12} {'Nodes':>10}"
        )
        print("-" * 90)

        for alg in ["A*", "RRT", "RRT*"]:
            if alg in result["algorithms"]:
                data = result["algorithms"][alg]
                if data["success_rate"] > 0:
                    print(
                        f"{alg:<12} {data['success_rate']:>7.0%} "
                        f"{data['avg_cost']:>9.2f} ± {data['std_cost']:<.1f} "
                        f"{data['avg_time']*1000:>8.1f}ms ± {data['std_time']*1000:<.1f} "
                        f"{data['avg_nodes']:>9.0f}"
                    )
                else:
                    print(
                        f"{alg:<12} {data['success_rate']:>7.0%} {'N/A':>12} {'N/A':>12} {'N/A':>10}"
                    )

        # Winner analysis
        best_quality = None
        best_speed = None
        best_quality_cost = float("inf")
        best_speed_time = float("inf")

        for alg in ["A*", "RRT", "RRT*"]:
            if alg in result["algorithms"]:
                data = result["algorithms"][alg]
                if data["success_rate"] > 0:
                    if data["avg_cost"] < best_quality_cost:
                        best_quality_cost = data["avg_cost"]
                        best_quality = alg
                    if data["avg_time"] < best_speed_time:
                        best_speed_time = data["avg_time"]
                        best_speed = alg

        if best_quality:
            print(f"\n  → Best path quality: {best_quality}")
        if best_speed:
            print(f"  → Fastest planning: {best_speed}")


def generate_recommendations():
    """Generate use case recommendations."""
    print("\n" + "=" * 90)
    print("ALGORITHM SELECTION GUIDE")
    print("=" * 90)

    recommendations = [
        {
            "algorithm": "A* (A-Star)",
            "best_for": [
                "Known, static environments",
                "Grid-based maps",
                "When optimal path is critical",
                "Real-time replanning with small changes",
            ],
            "avoid_when": [
                "Environment is too large (>1000x1000)",
                "High-dimensional spaces (>3D)",
                "Continuous state spaces",
                "Unknown environments",
            ],
            "use_cases": [
                "Indoor robot navigation",
                "Warehouse automation",
                "Game AI pathfinding",
                "Pre-computed route planning",
            ],
        },
        {
            "algorithm": "RRT (Rapidly-exploring Random Tree)",
            "best_for": [
                "Quick path finding (speed over quality)",
                "High-dimensional spaces",
                "Complex obstacle geometry",
                "Initial path exploration",
            ],
            "avoid_when": [
                "Path quality is critical",
                "Need deterministic results",
                "Small, simple environments (A* is better)",
                "Need optimal paths",
            ],
            "use_cases": [
                "Motion planning for robotic arms",
                "Initial drone path scouting",
                "3D navigation in cluttered spaces",
                "Real-time dynamic replanning",
            ],
        },
        {
            "algorithm": "RRT* (RRT-Star)",
            "best_for": [
                "When path quality matters",
                "Offline planning with time budget",
                "Complex 3D environments",
                "Scenarios requiring asymptotic optimality",
            ],
            "avoid_when": [
                "Real-time constraints (<100ms)",
                "Simple environments (A* is faster)",
                "Don't need optimal paths",
                "Very dynamic environments",
            ],
            "use_cases": [
                "Drone delivery route optimization",
                "Surgical robot path planning",
                "Autonomous vehicle route planning",
                "Inspection mission planning",
            ],
        },
    ]

    for rec in recommendations:
        print(f"\n{rec['algorithm']}")
        print("-" * 90)

        print("  ✓ Best for:")
        for item in rec["best_for"]:
            print(f"    • {item}")

        print("\n  ✗ Avoid when:")
        for item in rec["avoid_when"]:
            print(f"    • {item}")

        print("\n  💡 Practical use cases:")
        for item in rec["use_cases"]:
            print(f"    • {item}")

    print("\n" + "=" * 90)
    print("QUICK DECISION TREE")
    print("=" * 90)
    print(
        """
    Is your map grid-based and < 1000x1000?
    ├─ YES → Is optimality critical?
    │  ├─ YES → Use A* ⭐
    │  └─ NO  → Use RRT (faster)
    └─ NO  → Is path quality important?
       ├─ YES → Use RRT* ⭐
       └─ NO  → Use RRT (fastest exploration)
    
    Special considerations:
    • Real-time (< 100ms required) → A* or RRT
    • 3D or high-dimensional → RRT or RRT*
    • Need deterministic results → A* only
    • Continuous optimization → RRT*
    """
    )


def main():
    """Run comprehensive unified benchmark."""
    print("=" * 90)
    print("UNIFIED PATH PLANNING BENCHMARK")
    print("Comparing A*, RRT, and RRT* Algorithms")
    print("=" * 90)

    # Get all test environments
    environments = create_all_test_environments()

    print(f"\nTesting {len(environments)} environments with 3 algorithms")
    print(f"Total tests: {len(environments) * 3 * 5} runs")
    print()

    # Run benchmarks
    all_results = []
    for env in environments:
        result = benchmark_environment(env, num_runs=5)
        all_results.append(result)

        # Create comparison visualization for this environment
        create_comparison_visualization(env, result)

    # Generate summary outputs
    print_summary_table(all_results)
    create_summary_charts(all_results)
    generate_recommendations()

    print("\n" + "=" * 90)
    print("BENCHMARK COMPLETE")
    print("=" * 90)
    print("\nGenerated files:")
    print("  • unified_benchmark_summary.png - Overall comparison charts")
    print("  • comparison_*.png - Individual environment comparisons")
    print("\n✓ All results saved and visualized!")


if __name__ == "__main__":
    main()
