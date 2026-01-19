"""
Visualization tools for path planning algorithms.

This module provides utilities to visualize grids, paths, and planning results
using matplotlib for static images and analysis.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import numpy as np
from typing import List, Tuple, Optional, Dict
import os


class PathPlanningVisualizer:
    """
    Visualizer for path planning results.

    Features:
    - Grid and obstacle visualization
    - Path overlay with multiple algorithms
    - Start/goal markers
    - Explored nodes visualization
    - Comparison plots
    """

    def __init__(self, figsize=(10, 10)):
        self.figsize = figsize
        self.cmap = ListedColormap(["white", "black", "lightblue", "green", "red"])

    def visualize_environment(
        self,
        grid: np.ndarray,
        start: Tuple[int, int],
        goal: Tuple[int, int],
        title: str = "Environment",
    ):
        """
        Visualize environment with start and goal.

        Args:
            grid: Occupancy grid
            start: Start position (x, y)
            goal: Goal position (x, y)
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Display grid
        ax.imshow(grid, cmap=ListedColormap(["white", "gray"]), origin="lower")

        # Mark start and goal
        ax.plot(
            start[0],
            start[1],
            "go",
            markersize=15,
            label="Start",
            markeredgecolor="black",
            markeredgewidth=2,
        )
        ax.plot(
            goal[0],
            goal[1],
            "r*",
            markersize=20,
            label="Goal",
            markeredgecolor="black",
            markeredgewidth=2,
        )

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig, ax

    def visualize_path(
        self,
        grid: np.ndarray,
        path: List[Tuple[int, int]],
        start: Tuple[int, int],
        goal: Tuple[int, int],
        title: str = "Planned Path",
        explored_nodes: Optional[List[Tuple[int, int]]] = None,
    ):
        """
        Visualize a single path on the grid.

        Args:
            grid: Occupancy grid
            path: List of waypoints
            start: Start position
            goal: Goal position
            title: Plot title
            explored_nodes: Optional list of explored nodes to show
        """
        fig, ax = self.visualize_environment(grid, start, goal, title)

        # Show explored nodes if provided
        if explored_nodes:
            explored_x = [node[0] for node in explored_nodes]
            explored_y = [node[1] for node in explored_nodes]
            ax.plot(
                explored_x, explored_y, "c.", markersize=2, alpha=0.3, label="Explored"
            )

        # Draw path
        if path:
            path_x = [p[0] for p in path]
            path_y = [p[1] for p in path]
            ax.plot(path_x, path_y, "b-", linewidth=2, label="Path", alpha=0.7)
            ax.plot(path_x, path_y, "b.", markersize=4)

        ax.legend()
        plt.tight_layout()
        return fig, ax

    def compare_paths(
        self,
        grid: np.ndarray,
        paths: Dict[str, List[Tuple[int, int]]],
        start: Tuple[int, int],
        goal: Tuple[int, int],
        title: str = "Path Comparison",
    ):
        """
        Compare multiple paths from different algorithms.

        Args:
            grid: Occupancy grid
            paths: Dictionary mapping algorithm names to paths
            start: Start position
            goal: Goal position
            title: Plot title
        """
        fig, ax = self.visualize_environment(grid, start, goal, title)

        # Colors for different algorithms
        colors = ["blue", "red", "green", "orange", "purple", "brown"]

        for i, (alg_name, path) in enumerate(paths.items()):
            if path:
                path_x = [p[0] for p in path]
                path_y = [p[1] for p in path]
                color = colors[i % len(colors)]
                ax.plot(
                    path_x,
                    path_y,
                    "-",
                    color=color,
                    linewidth=2,
                    label=f"{alg_name} ({len(path)} nodes)",
                    alpha=0.7,
                )

        ax.legend()
        plt.tight_layout()
        return fig, ax

    def plot_performance_metrics(self, results: Dict[str, Dict], metrics: List[str]):
        """
        Plot performance metrics comparison.

        Args:
            results: Dictionary mapping algorithm names to their statistics
            metrics: List of metric names to plot
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))

        if n_metrics == 1:
            axes = [axes]

        algorithms = list(results.keys())

        for idx, metric in enumerate(metrics):
            values = [results[alg].get(metric, 0) for alg in algorithms]

            axes[idx].bar(algorithms, values, color="steelblue", edgecolor="black")
            axes[idx].set_title(metric.replace("_", " ").title(), fontweight="bold")
            axes[idx].set_ylabel(metric)
            axes[idx].grid(True, alpha=0.3, axis="y")

            # Rotate x-axis labels if needed
            if len(algorithms) > 3:
                axes[idx].tick_params(axis="x", rotation=45)

        plt.tight_layout()
        return fig, axes

    def plot_time_vs_quality(self, results: Dict[str, Dict]):
        """
        Plot computation time vs path quality trade-off.

        Args:
            results: Dictionary mapping algorithm names to their statistics
        """
        fig, ax = plt.subplots(figsize=(8, 6))

        for alg_name, stats in results.items():
            time = stats.get("computation_time", 0)
            cost = stats.get("path_cost", 0)
            ax.scatter(time, cost, s=200, alpha=0.6, edgecolors="black", linewidth=2)
            ax.annotate(
                alg_name,
                (time, cost),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_xlabel("Computation Time (seconds)", fontsize=12, fontweight="bold")
        ax.set_ylabel("Path Cost", fontsize=12, fontweight="bold")
        ax.set_title("Time vs Quality Trade-off", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig, ax

    def create_planning_animation_frames(
        self,
        grid: np.ndarray,
        path: List[Tuple[int, int]],
        start: Tuple[int, int],
        goal: Tuple[int, int],
        explored_sequence: List[List[Tuple[int, int]]],
        output_dir: str,
    ):
        """
        Create frames for animation of planning process.

        Args:
            grid: Occupancy grid
            path: Final path
            start: Start position
            goal: Goal position
            explored_sequence: List of explored nodes at each step
            output_dir: Directory to save frames
        """
        os.makedirs(output_dir, exist_ok=True)

        for i, explored in enumerate(explored_sequence):
            fig, ax = self.visualize_path(
                grid, [], start, goal, f"Planning Step {i+1}", explored_nodes=explored
            )

            filename = os.path.join(output_dir, f"frame_{i:04d}.png")
            plt.savefig(filename, dpi=100, bbox_inches="tight")
            plt.close(fig)

        # Final frame with complete path
        fig, ax = self.visualize_path(
            grid, path, start, goal, "Final Path", explored_nodes=explored_sequence[-1]
        )
        filename = os.path.join(output_dir, f"frame_{len(explored_sequence):04d}.png")
        plt.savefig(filename, dpi=100, bbox_inches="tight")
        plt.close(fig)

        print(f"Created {len(explored_sequence) + 1} animation frames in {output_dir}")

    def save_figure(self, fig, filename: str, dpi: int = 300):
        """Save figure to file."""
        fig.savefig(filename, dpi=dpi, bbox_inches="tight")
        print(f"Saved figure to {filename}")

    def visualize_path_with_tree(
        self,
        grid: np.ndarray,
        path: List[Tuple[int, int]],
        tree_edges: List[Tuple[Tuple[int, int], Tuple[int, int]]],
        start: Tuple[int, int],
        goal: Tuple[int, int],
        title: str = "RRT Path with Tree",
        save_path: Optional[str] = None,
        statistics: Optional[Dict] = None,
    ):
        """
        Visualize path with RRT tree for sampling-based planners.

        Args:
            grid: Occupancy grid
            path: List of waypoints in solution path
            tree_edges: List of (parent_pos, child_pos) tuples representing tree
            start: Start position
            goal: Goal position
            title: Plot title
            save_path: Optional path to save figure
            statistics: Optional dictionary with planning statistics
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Display grid
        ax.imshow(
            grid, cmap=ListedColormap(["white", "gray"]), origin="lower", alpha=0.8
        )

        # Draw tree edges
        for parent_pos, child_pos in tree_edges:
            ax.plot(
                [parent_pos[0], child_pos[0]],
                [parent_pos[1], child_pos[1]],
                "b-",
                alpha=0.3,
                linewidth=0.5,
            )

        # Draw solution path
        if path and len(path) > 1:
            path_x = [p[0] for p in path]
            path_y = [p[1] for p in path]
            ax.plot(path_x, path_y, "g-", linewidth=3, label="Path", zorder=10)
            ax.plot(path_x, path_y, "yo", markersize=4, zorder=11)

        # Mark start and goal
        ax.plot(
            start[0],
            start[1],
            "go",
            markersize=15,
            label="Start",
            markeredgecolor="black",
            markeredgewidth=2,
            zorder=12,
        )
        ax.plot(
            goal[0],
            goal[1],
            "r*",
            markersize=20,
            label="Goal",
            markeredgecolor="black",
            markeredgewidth=2,
            zorder=12,
        )

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add statistics text box if provided
        if statistics:
            stats_text = []
            if path:
                stats_text.append(f"Path Length: {len(path)} waypoints")
            if "path_cost" in statistics:
                stats_text.append(f"Path Cost: {statistics['path_cost']:.2f}")
            if "planning_time" in statistics:
                stats_text.append(f"Time: {statistics['planning_time']:.5f}s")
            if "nodes_explored" in statistics:
                stats_text.append(f"Nodes Explored: {statistics['nodes_explored']}")
            if "tree_size" in statistics:
                stats_text.append(f"Tree Size: {statistics['tree_size']}")
            if "rewire_count" in statistics:
                stats_text.append(f"Rewire Count: {statistics['rewire_count']}")

            if stats_text:
                textstr = "\n".join(stats_text)
                props = dict(boxstyle="round", facecolor="wheat", alpha=0.8)
                ax.text(
                    0.02,
                    0.98,
                    textstr,
                    transform=ax.transAxes,
                    fontsize=10,
                    verticalalignment="top",
                    bbox=props,
                )

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved visualization to {save_path}")

        plt.show()
        plt.close()


def visualize_grid_text(
    grid: np.ndarray,
    path: Optional[List[Tuple[int, int]]] = None,
    start: Optional[Tuple[int, int]] = None,
    goal: Optional[Tuple[int, int]] = None,
):
    """
    Print ASCII visualization of grid (useful for debugging).

    Args:
        grid: Occupancy grid
        path: Optional path to mark
        start: Optional start position
        goal: Optional goal position
    """
    display_grid = grid.copy().astype(object)

    # Mark path
    if path:
        for x, y in path:
            if display_grid[y, x] == 0:
                display_grid[y, x] = "·"

    # Mark start and goal
    if start:
        display_grid[start[1], start[0]] = "S"
    if goal:
        display_grid[goal[1], goal[0]] = "G"

    # Replace 0 and 1 with symbols
    display_grid = np.where(display_grid == 0, " ", display_grid)
    display_grid = np.where(display_grid == 1, "█", display_grid)

    # Print grid
    print("┌" + "─" * grid.shape[1] + "┐")
    for row in display_grid:
        print("│" + "".join(str(cell) for cell in row) + "│")
    print("└" + "─" * grid.shape[1] + "┘")


if __name__ == "__main__":
    # Test visualization
    from astar_planner.environments import create_simple_corridor
    from astar_planner.astar_algorithm import AStarPlanner

    print("Testing visualization...")

    # Create environment
    env = create_simple_corridor()

    # Plan path
    planner = AStarPlanner(allow_diagonal=True)
    planner.set_grid(env.grid)
    path = planner.plan(env.start, env.goal)

    # Visualize
    viz = PathPlanningVisualizer()

    # Show environment
    fig, ax = viz.visualize_environment(
        env.grid, env.start, env.goal, "Test Environment"
    )
    plt.show()

    # Show path
    if path:
        fig, ax = viz.visualize_path(env.grid, path, env.start, env.goal, "A* Path")
        plt.show()

        # ASCII visualization
        print("\nASCII Visualization:")
        visualize_grid_text(env.grid, path, env.start, env.goal)
