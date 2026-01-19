"""
RRT (Rapidly-exploring Random Tree) Algorithm Implementation

RRT is a sampling-based path planning algorithm that builds a tree by randomly
sampling points in the configuration space and connecting them to the nearest
existing node in the tree.

Key characteristics:
- Probabilistically complete (will find a solution if one exists given enough time)
- Fast exploration of unknown spaces
- Not optimal (does not guarantee shortest path)
- Works well in high-dimensional spaces
- Good for complex environments with narrow passages

Algorithm steps:
1. Initialize tree with start node
2. Sample random point in free space
3. Find nearest node in tree to sampled point
4. Extend tree from nearest node toward sampled point
5. Check for collision along extension
6. If collision-free, add new node to tree
7. Check if goal is reached
8. Repeat until goal found or max iterations reached
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import time


class RRTNode:
    """
    Represents a node in the RRT tree.

    Attributes:
        position: (x, y) coordinates in grid space
        parent: Reference to parent node in tree
        cost: Cost from start to this node (path length)
    """

    def __init__(self, position: Tuple[int, int], parent: Optional["RRTNode"] = None):
        self.position = position
        self.parent = parent
        self.cost = 0.0

        # Calculate cost if parent exists
        if parent is not None:
            dx = position[0] - parent.position[0]
            dy = position[1] - parent.position[1]
            self.cost = parent.cost + np.sqrt(dx * dx + dy * dy)

    def __repr__(self):
        return f"RRTNode(pos={self.position}, cost={self.cost:.2f})"


class RRTPlanner:
    """
    RRT Path Planner Implementation.

    This planner builds a tree by randomly sampling points and connecting them
    to the nearest node in the tree. It explores the space until it finds a
    path to the goal or reaches max iterations.
    """

    def __init__(
        self,
        step_size: float = 10.0,
        max_iterations: int = 5000,
        goal_sample_rate: float = 0.1,
        goal_tolerance: float = 5.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize RRT planner.

        Args:
            step_size: Maximum distance to extend tree in each iteration
            max_iterations: Maximum number of sampling iterations
            goal_sample_rate: Probability of sampling goal instead of random point (0-1)
            goal_tolerance: Distance threshold for reaching goal
            seed: Random seed for reproducibility (None for random)
        """
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_sample_rate = goal_sample_rate
        self.goal_tolerance = goal_tolerance

        # Statistics
        self.nodes_explored = 0
        self.planning_time = 0.0

        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)

    def plan(
        self, grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Plan path from start to goal using RRT algorithm.

        Args:
            grid: 2D numpy array where 0=free, 1=obstacle
            start: Start position (x, y)
            goal: Goal position (x, y)

        Returns:
            List of (x, y) waypoints from start to goal, or None if no path found
        """
        start_time = time.time()
        self.nodes_explored = 0

        # Validate inputs
        if not self._is_valid_position(grid, start):
            print(f"Start position {start} is invalid or in obstacle")
            return None

        if not self._is_valid_position(grid, goal):
            print(f"Goal position {goal} is invalid or in obstacle")
            return None

        # Initialize tree with start node
        start_node = RRTNode(start)
        self.tree = [start_node]
        self.tree_dict = {start: start_node}  # For faster lookup

        # Main RRT loop
        for iteration in range(self.max_iterations):
            # Sample random point (or goal with some probability)
            if np.random.random() < self.goal_sample_rate:
                sample_point = goal
            else:
                sample_point = self._sample_random_point(grid)

            # Find nearest node in tree
            nearest_node = self._find_nearest_node(sample_point)

            # Extend tree toward sample point
            new_node = self._extend_tree(grid, nearest_node, sample_point)

            if new_node is not None:
                self.tree.append(new_node)
                self.tree_dict[new_node.position] = new_node
                self.nodes_explored += 1

                # Check if goal is reached
                if self._is_goal_reached(new_node.position, goal):
                    # Goal reached! Extract path
                    path = self._extract_path(new_node)
                    self.planning_time = time.time() - start_time
                    return path

        # Max iterations reached without finding goal
        self.planning_time = time.time() - start_time
        print(f"RRT failed to find path after {self.max_iterations} iterations")
        return None

    def _is_valid_position(self, grid: np.ndarray, position: Tuple[int, int]) -> bool:
        """Check if position is within bounds and not in obstacle."""
        x, y = position
        rows, cols = grid.shape

        if x < 0 or x >= cols or y < 0 or y >= rows:
            return False

        return grid[y, x] == 0

    def _sample_random_point(self, grid: np.ndarray) -> Tuple[int, int]:
        """Sample a random point in the free space."""
        rows, cols = grid.shape

        # Try to sample from free space (with fallback)
        for _ in range(100):  # Max attempts to find free space
            x = np.random.randint(0, cols)
            y = np.random.randint(0, rows)
            if grid[y, x] == 0:
                return (x, y)

        # Fallback: return random point even if in obstacle
        # (will be rejected in collision check)
        return (np.random.randint(0, cols), np.random.randint(0, rows))

    def _find_nearest_node(self, point: Tuple[int, int]) -> RRTNode:
        """Find the nearest node in tree to given point."""
        min_dist = float("inf")
        nearest = self.tree[0]

        for node in self.tree:
            dist = self._distance(node.position, point)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def _distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
        """Calculate Euclidean distance between two positions."""
        dx = pos1[0] - pos2[0]
        dy = pos1[1] - pos2[1]
        return np.sqrt(dx * dx + dy * dy)

    def _extend_tree(
        self, grid: np.ndarray, from_node: RRTNode, to_point: Tuple[int, int]
    ) -> Optional[RRTNode]:
        """
        Extend tree from nearest node toward sample point.

        Returns new node if extension is collision-free, None otherwise.
        """
        # Calculate direction vector
        dx = to_point[0] - from_node.position[0]
        dy = to_point[1] - from_node.position[1]
        distance = np.sqrt(dx * dx + dy * dy)

        if distance < 0.01:  # Too close, skip
            return None

        # Normalize and scale by step size
        step_distance = min(self.step_size, distance)
        new_x = from_node.position[0] + int((dx / distance) * step_distance)
        new_y = from_node.position[1] + int((dy / distance) * step_distance)
        new_position = (new_x, new_y)

        # Check if new position is valid and collision-free path
        if not self._is_valid_position(grid, new_position):
            return None

        if not self._is_collision_free_path(grid, from_node.position, new_position):
            return None

        # Create new node
        new_node = RRTNode(new_position, parent=from_node)
        return new_node

    def _is_collision_free_path(
        self, grid: np.ndarray, pos1: Tuple[int, int], pos2: Tuple[int, int]
    ) -> bool:
        """
        Check if path between two positions is collision-free using line interpolation.
        """
        x1, y1 = pos1
        x2, y2 = pos2

        # Number of points to check along the path
        distance = max(abs(x2 - x1), abs(y2 - y1))
        num_checks = max(int(distance), 1)

        for i in range(num_checks + 1):
            t = i / num_checks if num_checks > 0 else 0
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))

            if not self._is_valid_position(grid, (x, y)):
                return False

        return True

    def _is_goal_reached(
        self, position: Tuple[int, int], goal: Tuple[int, int]
    ) -> bool:
        """Check if position is close enough to goal."""
        distance = self._distance(position, goal)
        return distance <= self.goal_tolerance

    def _extract_path(self, goal_node: RRTNode) -> List[Tuple[int, int]]:
        """
        Extract path from start to goal by following parent pointers.
        """
        path = []
        current = goal_node

        while current is not None:
            path.append(current.position)
            current = current.parent

        # Reverse to get path from start to goal
        path.reverse()
        return path

    def get_tree_edges(self) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """
        Get all edges in the tree for visualization.

        Returns:
            List of (parent_pos, child_pos) tuples
        """
        edges = []
        for node in self.tree:
            if node.parent is not None:
                edges.append((node.parent.position, node.position))
        return edges

    def get_statistics(self) -> Dict[str, any]:
        """Get planning statistics."""
        return {
            "nodes_explored": self.nodes_explored,
            "planning_time": self.planning_time,
            "tree_size": len(self.tree),
        }


def test_rrt_basic():
    """Basic test of RRT algorithm."""
    # Create simple 20x20 grid with obstacle in middle
    grid = np.zeros((20, 20), dtype=int)
    grid[8:12, 8:12] = 1  # Central obstacle

    start = (2, 2)
    goal = (17, 17)

    planner = RRTPlanner(
        step_size=5.0, max_iterations=1000, goal_sample_rate=0.1, seed=42
    )

    path = planner.plan(grid, start, goal)

    if path:
        print(f"✓ Path found with {len(path)} waypoints")
        print(f"  Nodes explored: {planner.nodes_explored}")
        print(f"  Planning time: {planner.planning_time:.4f}s")
        print(f"  Path: {path[:3]} ... {path[-3:]}")
        return True
    else:
        print("✗ No path found")
        return False


if __name__ == "__main__":
    print("RRT Algorithm Test")
    print("=" * 50)
    test_rrt_basic()
