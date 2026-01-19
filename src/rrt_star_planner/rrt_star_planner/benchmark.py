"""
RRT* Benchmark Script.

Compares RRT* performance with A* and RRT across different environments.
"""

import sys
import os
import time
import numpy as np
from typing import List, Tuple, Dict, Optional

# Add other planners to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../astar_planner"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../rrt_planner"))

from astar_planner.environments import create_all_test_environments  # type: ignore
from astar_planner.astar_algorithm import AStarPlanner  # type: ignore
from rrt_planner.rrt_algorithm import RRTPlanner  # type: ignore
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner


def calculate_path_cost(path: List[Tuple[int, int]]) -> float:
    """Calculate total Euclidean path cost."""
    if not path or len(path) < 2:
        return 0.0

    cost = 0.0
    for i in range(len(path) - 1):
        dx = path[i + 1][0] - path[i][0]
        dy = path[i + 1][1] - path[i][1]
        cost += np.sqrt(dx**2 + dy**2)
    return cost


def run_benchmark(env, num_runs: int = 5) -> Dict:
    """Run benchmark comparing all three algorithms."""

    print(f"\n{'='*70}")
    print(f"Benchmarking: {env.name}")
    print(f"{'='*70}")
    print(f"Grid: {env.width}x{env.height}, Runs: {num_runs}")
    print()

    results = {
        "environment": env.name,
        "grid_size": (env.width, env.height),
        "start": env.start,
        "goal": env.goal,
        "algorithms": {},
    }

    # Benchmark A*
    print("Running A*...")
    astar_times = []
    astar_costs = []
    astar_lengths = []
    astar_nodes = []
    astar_successes = 0

    for run in range(num_runs):
        planner = AStarPlanner(heuristic="euclidean")
        path = planner.plan(env.grid, env.start, env.goal)

        if path:
            stats = planner.get_statistics()
            astar_times.append(stats["planning_time"])
            astar_costs.append(calculate_path_cost(path))
            astar_lengths.append(len(path))
            astar_nodes.append(stats["nodes_explored"])
            astar_successes += 1

    if astar_successes > 0:
        results["algorithms"]["A*"] = {
            "success_rate": astar_successes / num_runs,
            "avg_time": np.mean(astar_times),
            "std_time": np.std(astar_times),
            "avg_cost": np.mean(astar_costs),
            "std_cost": np.std(astar_costs),
            "avg_length": np.mean(astar_lengths),
            "avg_nodes": np.mean(astar_nodes),
        }
        print(f"  Success: {astar_successes}/{num_runs}")
        print(f"  Time: {np.mean(astar_times):.4f}s ± {np.std(astar_times):.4f}s")
        print(f"  Cost: {np.mean(astar_costs):.2f} ± {np.std(astar_costs):.2f}")
    else:
        results["algorithms"]["A*"] = {"success_rate": 0}
        print(f"  Failed all runs")

    # Benchmark RRT
    print("\nRunning RRT...")
    rrt_times = []
    rrt_costs = []
    rrt_lengths = []
    rrt_nodes = []
    rrt_successes = 0

    for run in range(num_runs):
        planner = RRTPlanner(
            step_size=8.0,
            max_iterations=5000,
            goal_sample_rate=0.15,
            goal_tolerance=5.0,
            seed=run,  # Different seed each run
        )
        path = planner.plan(env.grid, env.start, env.goal)

        if path:
            stats = planner.get_statistics()
            rrt_times.append(stats["planning_time"])
            rrt_costs.append(calculate_path_cost(path))
            rrt_lengths.append(len(path))
            rrt_nodes.append(stats["nodes_explored"])
            rrt_successes += 1

    if rrt_successes > 0:
        results["algorithms"]["RRT"] = {
            "success_rate": rrt_successes / num_runs,
            "avg_time": np.mean(rrt_times),
            "std_time": np.std(rrt_times),
            "avg_cost": np.mean(rrt_costs),
            "std_cost": np.std(rrt_costs),
            "avg_length": np.mean(rrt_lengths),
            "avg_nodes": np.mean(rrt_nodes),
        }
        print(f"  Success: {rrt_successes}/{num_runs}")
        print(f"  Time: {np.mean(rrt_times):.4f}s ± {np.std(rrt_times):.4f}s")
        print(f"  Cost: {np.mean(rrt_costs):.2f} ± {np.std(rrt_costs):.2f}")
    else:
        results["algorithms"]["RRT"] = {"success_rate": 0}
        print(f"  Failed all runs")

    # Benchmark RRT*
    print("\nRunning RRT*...")
    rrt_star_times = []
    rrt_star_costs = []
    rrt_star_lengths = []
    rrt_star_nodes = []
    rrt_star_rewires = []
    rrt_star_successes = 0

    for run in range(num_runs):
        planner = RRTStarPlanner(
            step_size=8.0,
            max_iterations=5000,
            goal_sample_rate=0.15,
            goal_tolerance=5.0,
            search_radius=25.0,
            seed=run,  # Different seed each run
        )
        path = planner.plan(env.grid, env.start, env.goal)

        if path:
            stats = planner.get_statistics()
            rrt_star_times.append(stats["planning_time"])
            rrt_star_costs.append(calculate_path_cost(path))
            rrt_star_lengths.append(len(path))
            rrt_star_nodes.append(stats["nodes_explored"])
            rrt_star_rewires.append(stats["rewire_count"])
            rrt_star_successes += 1

    if rrt_star_successes > 0:
        results["algorithms"]["RRT*"] = {
            "success_rate": rrt_star_successes / num_runs,
            "avg_time": np.mean(rrt_star_times),
            "std_time": np.std(rrt_star_times),
            "avg_cost": np.mean(rrt_star_costs),
            "std_cost": np.std(rrt_star_costs),
            "avg_length": np.mean(rrt_star_lengths),
            "avg_nodes": np.mean(rrt_star_nodes),
            "avg_rewires": np.mean(rrt_star_rewires),
        }
        print(f"  Success: {rrt_star_successes}/{num_runs}")
        print(f"  Time: {np.mean(rrt_star_times):.4f}s ± {np.std(rrt_star_times):.4f}s")
        print(f"  Cost: {np.mean(rrt_star_costs):.2f} ± {np.std(rrt_star_costs):.2f}")
        print(
            f"  Rewires: {np.mean(rrt_star_rewires):.0f} ± {np.std(rrt_star_rewires):.0f}"
        )
    else:
        results["algorithms"]["RRT*"] = {"success_rate": 0}
        print(f"  Failed all runs")

    return results


def print_comparison_table(all_results: List[Dict]):
    """Print a comparison table of all benchmarks."""

    print(f"\n{'='*70}")
    print("BENCHMARK COMPARISON SUMMARY")
    print(f"{'='*70}\n")

    for result in all_results:
        env = result["environment"]
        print(f"\n{env}")
        print("-" * 70)

        # Header
        print(
            f"{'Algorithm':<12} {'Success':>8} {'Time (s)':>12} {'Cost':>12} {'Nodes':>10}"
        )
        print("-" * 70)

        # A*
        if "A*" in result["algorithms"]:
            data = result["algorithms"]["A*"]
            if data["success_rate"] > 0:
                print(
                    f"{'A*':<12} {data['success_rate']:>7.0%} "
                    f"{data['avg_time']:>9.4f} ± {data['std_time']:<.3f} "
                    f"{data['avg_cost']:>8.2f} ± {data['std_cost']:<.2f} "
                    f"{data['avg_nodes']:>9.0f}"
                )
            else:
                print(
                    f"{'A*':<12} {data['success_rate']:>7.0%} {'N/A':>12} {'N/A':>12} {'N/A':>10}"
                )

        # RRT
        if "RRT" in result["algorithms"]:
            data = result["algorithms"]["RRT"]
            if data["success_rate"] > 0:
                print(
                    f"{'RRT':<12} {data['success_rate']:>7.0%} "
                    f"{data['avg_time']:>9.4f} ± {data['std_time']:<.3f} "
                    f"{data['avg_cost']:>8.2f} ± {data['std_cost']:<.2f} "
                    f"{data['avg_nodes']:>9.0f}"
                )
            else:
                print(
                    f"{'RRT':<12} {data['success_rate']:>7.0%} {'N/A':>12} {'N/A':>12} {'N/A':>10}"
                )

        # RRT*
        if "RRT*" in result["algorithms"]:
            data = result["algorithms"]["RRT*"]
            if data["success_rate"] > 0:
                print(
                    f"{'RRT*':<12} {data['success_rate']:>7.0%} "
                    f"{data['avg_time']:>9.4f} ± {data['std_time']:<.3f} "
                    f"{data['avg_cost']:>8.2f} ± {data['std_cost']:<.2f} "
                    f"{data['avg_nodes']:>9.0f}"
                )
                print(f"             {'Rewires: ' + str(int(data['avg_rewires']))}")
            else:
                print(
                    f"{'RRT*':<12} {data['success_rate']:>7.0%} {'N/A':>12} {'N/A':>12} {'N/A':>10}"
                )

        # Best algorithm
        best_algo = None
        best_cost = float("inf")

        for algo in ["A*", "RRT", "RRT*"]:
            if algo in result["algorithms"]:
                data = result["algorithms"][algo]
                if (
                    data["success_rate"] > 0
                    and "avg_cost" in data
                    and data["avg_cost"] < best_cost
                ):
                    best_cost = data["avg_cost"]
                    best_algo = algo

        if best_algo:
            print(f"\n  → Best path quality: {best_algo}")


def main():
    """Run comprehensive benchmark."""
    print("RRT* COMPREHENSIVE BENCHMARK")
    print("=" * 70)
    print("Comparing A*, RRT, and RRT* across multiple environments")
    print("=" * 70)

    # Get all test environments
    environments = create_all_test_environments()

    all_results = []

    for env in environments:
        results = run_benchmark(env, num_runs=5)
        all_results.append(results)

    # Print comparison
    print_comparison_table(all_results)

    print(f"\n{'='*70}")
    print("KEY INSIGHTS")
    print(f"{'='*70}")
    print("• A*: Optimal paths, deterministic, best for grid-based planning")
    print("• RRT: Fast exploration, probabilistic, good for high-dimensional spaces")
    print("• RRT*: Asymptotically optimal, uses rewiring for path improvement")
    print("• RRT* trades computation time for better path quality vs RRT")
    print("• A* remains optimal for grid-based scenarios when applicable")
    print()


if __name__ == "__main__":
    main()
