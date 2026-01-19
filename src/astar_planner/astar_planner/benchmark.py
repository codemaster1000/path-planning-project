"""
Benchmarking framework for path planning algorithms.

This module provides comprehensive benchmarking and comparison tools
for evaluating different path planning algorithms.
"""

import time
import numpy as np
from typing import List, Dict, Tuple, Callable, Optional
import json
from datetime import datetime
import matplotlib.pyplot as plt

from astar_planner.astar_algorithm import AStarPlanner
from astar_planner.environments import Environment, create_all_test_environments
from astar_planner.visualization import PathPlanningVisualizer


class BenchmarkResult:
    """
    Stores results from a single benchmark run.
    """

    def __init__(self, algorithm_name: str, environment_name: str):
        self.algorithm_name = algorithm_name
        self.environment_name = environment_name
        self.success = False
        self.path = None
        self.path_length = 0
        self.path_cost = 0.0
        self.computation_time = 0.0
        self.nodes_explored = 0
        self.memory_usage = 0
        self.error_message = None

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        return {
            "algorithm": self.algorithm_name,
            "environment": self.environment_name,
            "success": self.success,
            "path_length": self.path_length,
            "path_cost": self.path_cost,
            "computation_time": self.computation_time,
            "nodes_explored": self.nodes_explored,
            "memory_usage": self.memory_usage,
            "error_message": self.error_message,
        }


class PathPlanningBenchmark:
    """
    Comprehensive benchmarking system for path planning algorithms.

    Features:
    - Run algorithms on multiple test environments
    - Collect detailed performance metrics
    - Generate comparison reports
    - Create visualizations
    """

    def __init__(self):
        self.results: List[BenchmarkResult] = []
        self.environments: List[Environment] = []
        self.algorithms: Dict[str, Callable] = {}

    def register_algorithm(self, name: str, planner_factory: Callable):
        """
        Register an algorithm for benchmarking.

        Args:
            name: Algorithm name
            planner_factory: Function that returns a configured planner instance
        """
        self.algorithms[name] = planner_factory
        print(f"Registered algorithm: {name}")

    def add_environment(self, env: Environment):
        """Add an environment to test suite."""
        self.environments.append(env)

    def add_all_standard_environments(self):
        """Add all standard test environments."""
        self.environments = create_all_test_environments()
        print(f"Added {len(self.environments)} standard environments")

    def run_single_test(
        self, planner, env: Environment, algorithm_name: str
    ) -> BenchmarkResult:
        """
        Run a single test case.

        Args:
            planner: Planner instance
            env: Test environment
            algorithm_name: Name of algorithm

        Returns:
            BenchmarkResult with metrics
        """
        result = BenchmarkResult(algorithm_name, env.name)

        try:
            # Set up planner
            planner.set_grid(env.grid)

            # Plan path
            start_time = time.time()
            path = planner.plan(env.start, env.goal)
            end_time = time.time()

            # Record results
            if path:
                result.success = True
                result.path = path
                result.path_length = len(path)
                result.computation_time = end_time - start_time

                # Get statistics from planner
                stats = planner.get_statistics()
                result.path_cost = stats.get("path_cost", 0.0)
                result.nodes_explored = stats.get("nodes_explored", 0)
                result.computation_time = stats.get(
                    "computation_time", result.computation_time
                )
            else:
                result.success = False
                result.error_message = "No path found"
                result.computation_time = end_time - start_time

        except Exception as e:
            result.success = False
            result.error_message = str(e)

        return result

    def run_benchmark(self, num_runs: int = 1, verbose: bool = True):
        """
        Run full benchmark suite.

        Args:
            num_runs: Number of times to run each test (for averaging)
            verbose: Print progress information
        """
        self.results = []
        total_tests = len(self.algorithms) * len(self.environments) * num_runs
        test_count = 0

        if verbose:
            print(f"\nRunning benchmark suite:")
            print(f"  Algorithms: {len(self.algorithms)}")
            print(f"  Environments: {len(self.environments)}")
            print(f"  Runs per test: {num_runs}")
            print(f"  Total tests: {total_tests}\n")

        for alg_name, planner_factory in self.algorithms.items():
            if verbose:
                print(f"\n{'='*60}")
                print(f"Testing: {alg_name}")
                print(f"{'='*60}")

            for env in self.environments:
                if verbose:
                    print(f"\n  Environment: {env.name} ({env.width}x{env.height})")

                # Run multiple times and average
                run_results = []

                for run in range(num_runs):
                    planner = planner_factory()
                    result = self.run_single_test(planner, env, alg_name)
                    run_results.append(result)
                    test_count += 1

                    if verbose and num_runs > 1:
                        print(f"    Run {run+1}/{num_runs}: ", end="")
                    elif verbose:
                        print(f"    ", end="")

                    if result.success:
                        if verbose:
                            print(
                                f"✓ Path: {result.path_length} nodes, "
                                f"Cost: {result.path_cost:.2f}, "
                                f"Time: {result.computation_time:.4f}s, "
                                f"Explored: {result.nodes_explored}"
                            )
                    else:
                        if verbose:
                            print(f"✗ Failed: {result.error_message}")

                # Average results if multiple runs
                if num_runs > 1:
                    avg_result = self._average_results(run_results)
                    self.results.append(avg_result)
                else:
                    self.results.append(run_results[0])

        if verbose:
            print(f"\n{'='*60}")
            print(f"Benchmark complete: {test_count} tests executed")
            print(f"{'='*60}\n")

    def _average_results(self, results: List[BenchmarkResult]) -> BenchmarkResult:
        """Average multiple benchmark results."""
        if not results:
            return None

        avg_result = BenchmarkResult(
            results[0].algorithm_name, results[0].environment_name
        )

        # Only average if all runs succeeded
        successful_runs = [r for r in results if r.success]
        if successful_runs:
            avg_result.success = True
            avg_result.path = successful_runs[0].path  # Keep first path
            avg_result.path_length = int(
                np.mean([r.path_length for r in successful_runs])
            )
            avg_result.path_cost = np.mean([r.path_cost for r in successful_runs])
            avg_result.computation_time = np.mean(
                [r.computation_time for r in successful_runs]
            )
            avg_result.nodes_explored = int(
                np.mean([r.nodes_explored for r in successful_runs])
            )
        else:
            avg_result.success = False
            avg_result.error_message = results[0].error_message

        return avg_result

    def get_summary_statistics(self) -> Dict:
        """
        Calculate summary statistics across all tests.

        Returns:
            Dictionary with summary statistics per algorithm
        """
        summary = {}

        for alg_name in self.algorithms.keys():
            alg_results = [r for r in self.results if r.algorithm_name == alg_name]
            successful = [r for r in alg_results if r.success]

            summary[alg_name] = {
                "total_tests": len(alg_results),
                "successful": len(successful),
                "success_rate": (
                    len(successful) / len(alg_results) if alg_results else 0
                ),
                "avg_computation_time": (
                    np.mean([r.computation_time for r in successful])
                    if successful
                    else 0
                ),
                "avg_path_cost": (
                    np.mean([r.path_cost for r in successful]) if successful else 0
                ),
                "avg_nodes_explored": (
                    np.mean([r.nodes_explored for r in successful]) if successful else 0
                ),
                "avg_path_length": (
                    np.mean([r.path_length for r in successful]) if successful else 0
                ),
                "total_time": sum([r.computation_time for r in alg_results]),
            }

        return summary

    def print_summary(self):
        """Print formatted summary of benchmark results."""
        summary = self.get_summary_statistics()

        print("\n" + "=" * 80)
        print(" BENCHMARK SUMMARY".center(80))
        print("=" * 80)

        for alg_name, stats in summary.items():
            print(f"\n{alg_name}:")
            print(
                f"  Success Rate:       {stats['success_rate']*100:.1f}% "
                f"({stats['successful']}/{stats['total_tests']})"
            )
            print(f"  Avg Computation:    {stats['avg_computation_time']:.4f}s")
            print(f"  Avg Path Cost:      {stats['avg_path_cost']:.2f}")
            print(f"  Avg Path Length:    {stats['avg_path_length']:.0f} waypoints")
            print(f"  Avg Nodes Explored: {stats['avg_nodes_explored']:.0f}")
            print(f"  Total Time:         {stats['total_time']:.4f}s")

        print("\n" + "=" * 80)

    def generate_comparison_report(self, output_file: str):
        """
        Generate detailed comparison report.

        Args:
            output_file: Path to output markdown file
        """
        summary = self.get_summary_statistics()

        with open(output_file, "w") as f:
            f.write("# Path Planning Algorithms Benchmark Report\n\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("## Summary Statistics\n\n")
            f.write(
                "| Algorithm | Success Rate | Avg Time (s) | Avg Cost | Avg Path Length | Avg Nodes Explored |\n"
            )
            f.write(
                "|-----------|--------------|--------------|----------|-----------------|--------------------|\n"
            )

            for alg_name, stats in summary.items():
                f.write(
                    f"| {alg_name} | "
                    f"{stats['success_rate']*100:.1f}% | "
                    f"{stats['avg_computation_time']:.4f} | "
                    f"{stats['avg_path_cost']:.2f} | "
                    f"{stats['avg_path_length']:.0f} | "
                    f"{stats['avg_nodes_explored']:.0f} |\n"
                )

            f.write("\n## Detailed Results by Environment\n\n")

            for env in self.environments:
                f.write(f"### {env.name}\n\n")
                f.write(f"- **Size**: {env.width}x{env.height}\n")
                f.write(f"- **Description**: {env.description}\n")
                f.write(f"- **Start**: {env.start}, **Goal**: {env.goal}\n\n")

                f.write(
                    "| Algorithm | Success | Time (s) | Cost | Path Length | Nodes Explored |\n"
                )
                f.write(
                    "|-----------|---------|----------|------|-------------|----------------|\n"
                )

                for alg_name in self.algorithms.keys():
                    result = next(
                        (
                            r
                            for r in self.results
                            if r.algorithm_name == alg_name
                            and r.environment_name == env.name
                        ),
                        None,
                    )

                    if result:
                        status = "✓" if result.success else "✗"
                        f.write(
                            f"| {alg_name} | {status} | "
                            f"{result.computation_time:.4f} | "
                            f"{result.path_cost:.2f} | "
                            f"{result.path_length} | "
                            f"{result.nodes_explored} |\n"
                        )

                f.write("\n")

        print(f"\nReport saved to: {output_file}")

    def save_results_json(self, output_file: str):
        """Save raw results to JSON file."""
        data = {
            "timestamp": datetime.now().isoformat(),
            "results": [r.to_dict() for r in self.results],
            "summary": self.get_summary_statistics(),
        }

        with open(output_file, "w") as f:
            json.dump(data, f, indent=2)

        print(f"Results saved to: {output_file}")

    def visualize_results(self, output_dir: str = "benchmark_plots"):
        """
        Generate visualization plots of benchmark results.

        Args:
            output_dir: Directory to save plots
        """
        import os

        os.makedirs(output_dir, exist_ok=True)

        summary = self.get_summary_statistics()
        algorithms = list(summary.keys())

        # 1. Success Rate Comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        success_rates = [summary[alg]["success_rate"] * 100 for alg in algorithms]
        bars = ax.bar(
            algorithms, success_rates, color="steelblue", edgecolor="black", linewidth=2
        )
        ax.set_ylabel("Success Rate (%)", fontsize=12, fontweight="bold")
        ax.set_title("Algorithm Success Rates", fontsize=14, fontweight="bold")
        ax.set_ylim([0, 105])
        ax.grid(True, alpha=0.3, axis="y")

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.1f}%",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(f"{output_dir}/success_rates.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Computation Time Comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        times = [summary[alg]["avg_computation_time"] for alg in algorithms]
        ax.bar(algorithms, times, color="coral", edgecolor="black", linewidth=2)
        ax.set_ylabel("Average Time (seconds)", fontsize=12, fontweight="bold")
        ax.set_title("Algorithm Computation Time", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/computation_time.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 3. Path Cost Comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        costs = [summary[alg]["avg_path_cost"] for alg in algorithms]
        ax.bar(algorithms, costs, color="lightgreen", edgecolor="black", linewidth=2)
        ax.set_ylabel("Average Path Cost", fontsize=12, fontweight="bold")
        ax.set_title("Path Quality Comparison", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/path_cost.png", dpi=300, bbox_inches="tight")
        plt.close()

        # 4. Nodes Explored Comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        nodes = [summary[alg]["avg_nodes_explored"] for alg in algorithms]
        ax.bar(algorithms, nodes, color="plum", edgecolor="black", linewidth=2)
        ax.set_ylabel("Average Nodes Explored", fontsize=12, fontweight="bold")
        ax.set_title("Search Efficiency", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(f"{output_dir}/nodes_explored.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"\nVisualization plots saved to: {output_dir}/")


def create_astar_planner(diagonal: bool = True, heuristic: str = "euclidean"):
    """Factory function for creating A* planner."""
    return AStarPlanner(allow_diagonal=diagonal, heuristic=heuristic)


if __name__ == "__main__":
    print("Path Planning Benchmark Suite\n")

    # Create benchmark
    benchmark = PathPlanningBenchmark()

    # Register A* variants
    benchmark.register_algorithm(
        "A* (Euclidean, 8-way)", lambda: create_astar_planner(True, "euclidean")
    )
    benchmark.register_algorithm(
        "A* (Manhattan, 4-way)", lambda: create_astar_planner(False, "manhattan")
    )
    benchmark.register_algorithm(
        "A* (Octile, 8-way)", lambda: create_astar_planner(True, "octile")
    )

    # Add test environments
    benchmark.add_all_standard_environments()

    # Run benchmark
    benchmark.run_benchmark(num_runs=3, verbose=True)

    # Print summary
    benchmark.print_summary()

    # Generate reports
    benchmark.generate_comparison_report("benchmark_report.md")
    benchmark.save_results_json("benchmark_results.json")
    benchmark.visualize_results("benchmark_plots")

    print("\n✓ Benchmark complete!")
