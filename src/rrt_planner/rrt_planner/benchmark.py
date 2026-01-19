"""
Benchmark script for RRT path planning algorithm.

This script runs comprehensive benchmarks across all test environments
and generates performance reports and visualizations.
"""

import sys
import os
import json
import time
from typing import List, Dict, Any

# Add astar_planner to path to access shared utilities
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../astar_planner"))

import numpy as np
import matplotlib.pyplot as plt

from rrt_planner.rrt_algorithm import RRTPlanner
from astar_planner.environments import create_all_test_environments  # type: ignore


class RRTBenchmark:
    """Benchmark suite for RRT path planning."""

    def __init__(self, num_runs: int = 5):
        """
        Initialize benchmark suite.

        Args:
            num_runs: Number of times to run each test for averaging
        """
        self.num_runs = num_runs
        self.results = []

    def run_benchmark(
        self, planner_configs: List[Dict[str, Any]], environments: List[Any]
    ):
        """
        Run benchmark across multiple planner configurations and environments.

        Args:
            planner_configs: List of planner configuration dictionaries
            environments: List of Environment objects
        """
        print("=" * 80)
        print("RRT BENCHMARK")
        print("=" * 80)
        print(
            f"Running {len(planner_configs)} configurations on {len(environments)} environments"
        )
        print(f"Averaging over {self.num_runs} runs per test")
        print()

        for config in planner_configs:
            config_name = config["name"]
            print(f"\nTesting configuration: {config_name}")
            print(
                f"  Parameters: step_size={config['step_size']}, "
                f"max_iter={config['max_iterations']}, "
                f"goal_rate={config['goal_sample_rate']}"
            )

            for env in environments:
                print(f"  Environment: {env.name}...", end=" ", flush=True)

                # Run multiple times and average
                run_results = []
                for run in range(self.num_runs):
                    planner = RRTPlanner(
                        step_size=config["step_size"],
                        max_iterations=config["max_iterations"],
                        goal_sample_rate=config["goal_sample_rate"],
                        goal_tolerance=config.get("goal_tolerance", 5.0),
                        seed=config.get("seed", None),
                    )

                    path = planner.plan(env.grid, env.start, env.goal)
                    stats = planner.get_statistics()

                    if path:
                        # Calculate path cost
                        path_cost = 0.0
                        for i in range(len(path) - 1):
                            dx = path[i + 1][0] - path[i][0]
                            dy = path[i + 1][1] - path[i][1]
                            path_cost += np.sqrt(dx * dx + dy * dy)

                        run_results.append(
                            {
                                "success": True,
                                "path_length": len(path),
                                "path_cost": path_cost,
                                "nodes_explored": stats["nodes_explored"],
                                "tree_size": stats["tree_size"],
                                "planning_time": stats["planning_time"],
                            }
                        )
                    else:
                        run_results.append({"success": False})

                # Calculate averages
                successful_runs = [r for r in run_results if r["success"]]
                success_rate = len(successful_runs) / self.num_runs

                if successful_runs:
                    avg_result = {
                        "config": config_name,
                        "environment": env.name,
                        "success_rate": success_rate,
                        "num_runs": self.num_runs,
                        "avg_path_length": np.mean(
                            [r["path_length"] for r in successful_runs]
                        ),
                        "std_path_length": np.std(
                            [r["path_length"] for r in successful_runs]
                        ),
                        "avg_path_cost": np.mean(
                            [r["path_cost"] for r in successful_runs]
                        ),
                        "std_path_cost": np.std(
                            [r["path_cost"] for r in successful_runs]
                        ),
                        "avg_nodes_explored": np.mean(
                            [r["nodes_explored"] for r in successful_runs]
                        ),
                        "std_nodes_explored": np.std(
                            [r["nodes_explored"] for r in successful_runs]
                        ),
                        "avg_tree_size": np.mean(
                            [r["tree_size"] for r in successful_runs]
                        ),
                        "avg_planning_time": np.mean(
                            [r["planning_time"] for r in successful_runs]
                        ),
                        "std_planning_time": np.std(
                            [r["planning_time"] for r in successful_runs]
                        ),
                    }
                    print(f"✓ Success rate: {success_rate*100:.0f}%")
                else:
                    avg_result = {
                        "config": config_name,
                        "environment": env.name,
                        "success_rate": 0.0,
                        "num_runs": self.num_runs,
                    }
                    print("✗ All runs failed")

                self.results.append(avg_result)

        print("\n" + "=" * 80)
        print("BENCHMARK COMPLETE")
        print("=" * 80)

    def save_results(self, filepath: str = "rrt_benchmark_results.json"):
        """Save benchmark results to JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.results, f, indent=2)
        print(f"\nResults saved to {filepath}")

    def generate_report(self, filepath: str = "rrt_benchmark_report.md"):
        """Generate markdown report of benchmark results."""
        with open(filepath, "w") as f:
            f.write("# RRT Path Planning Benchmark Report\n\n")
            f.write(f"**Number of runs per test:** {self.num_runs}\n\n")

            # Group by configuration
            configs = list(set(r["config"] for r in self.results))

            for config in configs:
                f.write(f"## Configuration: {config}\n\n")
                f.write(
                    "| Environment | Success Rate | Avg Path Cost | Avg Nodes | Avg Time (s) |\n"
                )
                f.write(
                    "|-------------|--------------|---------------|-----------|---------------|\n"
                )

                config_results = [r for r in self.results if r["config"] == config]
                for r in config_results:
                    if r["success_rate"] > 0:
                        f.write(
                            f"| {r['environment']:20s} | "
                            f"{r['success_rate']*100:5.0f}% | "
                            f"{r['avg_path_cost']:8.2f} | "
                            f"{r['avg_nodes_explored']:6.0f} | "
                            f"{r['avg_planning_time']:8.4f} |\n"
                        )
                    else:
                        f.write(
                            f"| {r['environment']:20s} | "
                            f"{r['success_rate']*100:5.0f}% | "
                            f"{'N/A':>8s} | "
                            f"{'N/A':>6s} | "
                            f"{'N/A':>8s} |\n"
                        )
                f.write("\n")

            # Summary statistics
            f.write("## Summary Statistics\n\n")
            for config in configs:
                config_results = [
                    r
                    for r in self.results
                    if r["config"] == config and r["success_rate"] > 0
                ]
                if config_results:
                    avg_success = np.mean([r["success_rate"] for r in config_results])
                    avg_time = np.mean([r["avg_planning_time"] for r in config_results])
                    avg_cost = np.mean([r["avg_path_cost"] for r in config_results])

                    f.write(f"**{config}:**\n")
                    f.write(f"- Average success rate: {avg_success*100:.1f}%\n")
                    f.write(f"- Average planning time: {avg_time:.4f}s\n")
                    f.write(f"- Average path cost: {avg_cost:.2f}\n\n")

        print(f"Report saved to {filepath}")

    def visualize_results(self, save_dir: str = "."):
        """Generate visualization plots of benchmark results."""
        if not self.results:
            print("No results to visualize")
            return

        # Filter successful results
        successful_results = [r for r in self.results if r.get("success_rate", 0) > 0]

        if not successful_results:
            print("No successful results to visualize")
            return

        # 1. Planning time comparison
        fig, ax = plt.subplots(figsize=(12, 6))

        configs = list(set(r["config"] for r in successful_results))
        environments = list(set(r["environment"] for r in successful_results))

        x = np.arange(len(environments))
        width = 0.8 / len(configs)

        for i, config in enumerate(configs):
            config_times = []
            config_stds = []
            for env in environments:
                matching = [
                    r
                    for r in successful_results
                    if r["config"] == config and r["environment"] == env
                ]
                if matching:
                    config_times.append(matching[0]["avg_planning_time"])
                    config_stds.append(matching[0].get("std_planning_time", 0))
                else:
                    config_times.append(0)
                    config_stds.append(0)

            ax.bar(
                x + i * width,
                config_times,
                width,
                label=config,
                yerr=config_stds,
                capsize=3,
            )

        ax.set_xlabel("Environment")
        ax.set_ylabel("Planning Time (s)")
        ax.set_title("RRT Planning Time Comparison")
        ax.set_xticks(x + width * (len(configs) - 1) / 2)
        ax.set_xticklabels(environments, rotation=45, ha="right")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "rrt_planning_time.png"), dpi=150)
        plt.close()

        # 2. Path cost comparison
        fig, ax = plt.subplots(figsize=(12, 6))

        for i, config in enumerate(configs):
            config_costs = []
            config_stds = []
            for env in environments:
                matching = [
                    r
                    for r in successful_results
                    if r["config"] == config and r["environment"] == env
                ]
                if matching:
                    config_costs.append(matching[0]["avg_path_cost"])
                    config_stds.append(matching[0].get("std_path_cost", 0))
                else:
                    config_costs.append(0)
                    config_stds.append(0)

            ax.bar(
                x + i * width,
                config_costs,
                width,
                label=config,
                yerr=config_stds,
                capsize=3,
            )

        ax.set_xlabel("Environment")
        ax.set_ylabel("Path Cost")
        ax.set_title("RRT Path Cost Comparison")
        ax.set_xticks(x + width * (len(configs) - 1) / 2)
        ax.set_xticklabels(environments, rotation=45, ha="right")
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "rrt_path_cost.png"), dpi=150)
        plt.close()

        # 3. Success rate
        fig, ax = plt.subplots(figsize=(12, 6))

        for i, config in enumerate(configs):
            success_rates = []
            for env in environments:
                matching = [
                    r
                    for r in self.results
                    if r["config"] == config and r["environment"] == env
                ]
                if matching:
                    success_rates.append(matching[0]["success_rate"] * 100)
                else:
                    success_rates.append(0)

            ax.bar(x + i * width, success_rates, width, label=config)

        ax.set_xlabel("Environment")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("RRT Success Rate by Environment")
        ax.set_xticks(x + width * (len(configs) - 1) / 2)
        ax.set_xticklabels(environments, rotation=45, ha="right")
        ax.set_ylim([0, 105])
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, "rrt_success_rate.png"), dpi=150)
        plt.close()

        print(f"\nVisualization plots saved to {save_dir}/")


def main():
    """Run RRT benchmark."""
    # Create test environments
    environments = create_all_test_environments()

    # Define planner configurations to test
    configs = [
        {
            "name": "RRT Standard",
            "step_size": 8.0,
            "max_iterations": 5000,
            "goal_sample_rate": 0.10,
            "goal_tolerance": 5.0,
        },
        {
            "name": "RRT Goal-Biased",
            "step_size": 8.0,
            "max_iterations": 5000,
            "goal_sample_rate": 0.20,
            "goal_tolerance": 5.0,
        },
        {
            "name": "RRT Small Steps",
            "step_size": 5.0,
            "max_iterations": 8000,
            "goal_sample_rate": 0.15,
            "goal_tolerance": 5.0,
        },
    ]

    # Run benchmark
    benchmark = RRTBenchmark(num_runs=5)
    benchmark.run_benchmark(configs, environments)

    # Save results
    benchmark.save_results("rrt_benchmark_results.json")
    benchmark.generate_report("rrt_benchmark_report.md")
    benchmark.visualize_results(".")

    print("\n✓ Benchmark complete!")
    print("  - Results: rrt_benchmark_results.json")
    print("  - Report: rrt_benchmark_report.md")
    print("  - Plots: rrt_*.png")


if __name__ == "__main__":
    main()
