"""
RRT* (RRT-star) Algorithm Implementation

RRT* is an optimized version of RRT that provides asymptotically optimal paths.
It improves upon RRT by:
1. Choosing the best parent from nearby nodes (not just nearest)
2. Rewiring the tree after adding new nodes to improve existing paths
3. Using a radius-based neighbor search

Key characteristics:
- Asymptotically optimal (converges to optimal solution as iterations increase)
- More computation per iteration than RRT
- Better path quality than basic RRT
- Probabilistically complete

Algorithm steps:
1. Initialize tree with start node
2. Sample random point in free space
3. Find nearest node in tree
4. Steer toward sample by step_size
5. Find nearby nodes within search radius
6. Choose best parent from nearby nodes (lowest cost)
7. Add new node with best parent
8. Rewire tree: check if nearby nodes can be improved through new node
9. Check if goal is reached
10. Repeat until goal found or max iterations
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
import time


class RRTStarNode:
    """
    Represents a node in the RRT* tree.

    Attributes:
        position: (x, y) coordinates in grid space
        parent: Reference to parent node in tree
        cost: Cost from start to this node (path length)
    """

    def __init__(
        self, position: Tuple[int, int], parent: Optional["RRTStarNode"] = None
    ):
        self.position = position
        self.parent = parent
        self.cost = 0.0

        # Calculate cost if parent exists
        if parent is not None:
            dx = position[0] - parent.position[0]
            dy = position[1] - parent.position[1]
            self.cost = parent.cost + np.sqrt(dx * dx + dy * dy)

    def __repr__(self):
        return f"RRTStarNode(pos={self.position}, cost={self.cost:.2f})"


class RRTStarPlanner:
    """
    RRT* Path Planner Implementation.

    This planner builds an optimized tree by rewiring connections to minimize
    path costs, achieving asymptotically optimal paths.
    """

    def __init__(
        self,
        step_size: float = 10.0,
        max_iterations: int = 5000,
        goal_sample_rate: float = 0.1,
        goal_tolerance: float = 5.0,
        search_radius: float = 30.0,
        seed: Optional[int] = None,
    ):
        """
        Initialize RRT* planner.

        Args:
            step_size: Maximum distance to extend tree in each iteration
            max_iterations: Maximum number of sampling iterations
            goal_sample_rate: Probability of sampling goal instead of random point (0-1)
            goal_tolerance: Distance threshold for reaching goal
            search_radius: Radius for finding nearby nodes for rewiring
            seed: Random seed for reproducibility (None for random)
        """
        self.step_size = step_size
        self.max_iterations = max_iterations
        self.goal_sample_rate = goal_sample_rate
        self.goal_tolerance = goal_tolerance
        self.search_radius = search_radius

        # Statistics
        self.nodes_explored = 0
        self.planning_time = 0.0
        self.rewire_count = 0

        # Set random seed for reproducibility
        if seed is not None:
            np.random.seed(seed)

    def plan(
        self, grid: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Plan path from start to goal using RRT* algorithm.

        Args:
            grid: 2D numpy array where 0=free, 1=obstacle
            start: Start position (x, y)
            goal: Goal position (x, y)

        Returns:
            List of (x, y) waypoints from start to goal, or None if no path found
        """
        start_time = time.time()
        self.nodes_explored = 0
        self.rewire_count = 0

        # Validate inputs
        if not self._is_valid_position(grid, start):
            print(f"Start position {start} is invalid or in obstacle")
            return None

        if not self._is_valid_position(grid, goal):
            print(f"Goal position {goal} is invalid or in obstacle")
            return None

        # Initialize tree with start node
        start_node = RRTStarNode(start)
        self.tree = [start_node]
        self.tree_dict = {start: start_node}  # For faster lookup

        # Main RRT* loop
        for iteration in range(self.max_iterations):
            # Sample random point (or goal with some probability)
            if np.random.random() < self.goal_sample_rate:
                sample_point = goal
            else:
                sample_point = self._sample_random_point(grid)

            # Find nearest node in tree
            nearest_node = self._find_nearest_node(sample_point)

            # Steer toward sample point
            new_position = self._steer(nearest_node.position, sample_point)

            # Check if path is collision-free
            if not self._is_collision_free_path(
                grid, nearest_node.position, new_position
            ):
                continue

            # Find nearby nodes within search radius
            nearby_nodes = self._find_nearby_nodes(new_position)

            # Choose best parent from nearby nodes
            best_parent = self._choose_best_parent(
                grid, nearby_nodes, nearest_node, new_position
            )

            # Create new node with best parent
            new_node = RRTStarNode(new_position, best_parent)
            self.tree.append(new_node)
            self.tree_dict[new_position] = new_node
            self.nodes_explored += 1

            # Rewire tree: check if nearby nodes can be improved through new node
            self._rewire(grid, nearby_nodes, new_node)

            # Check if goal is reached
            if self._is_goal_reached(new_node.position, goal):
                # Goal reached! Extract path
                path = self._extract_path(new_node)
                self.planning_time = time.time() - start_time
                return path

        # Max iterations reached without finding goal
        self.planning_time = time.time() - start_time
        print(f"RRT* failed to find path after {self.max_iterations} iterations")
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

    def _find_nearest_node(self, point: Tuple[int, int]) -> RRTStarNode:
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

    def _steer(
        self, from_pos: Tuple[int, int], to_pos: Tuple[int, int]
    ) -> Tuple[int, int]:
        """
        Steer from from_pos toward to_pos by at most step_size.

        Returns new position.
        """
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        distance = np.sqrt(dx * dx + dy * dy)

        if distance < 0.01:  # Too close
            return from_pos

        # Normalize and scale by step size
        step_distance = min(self.step_size, distance)
        new_x = int(from_pos[0] + (dx / distance) * step_distance)
        new_y = int(from_pos[1] + (dy / distance) * step_distance)

        return (new_x, new_y)

    def _is_collision_free_path(
        self, grid: np.ndarray, pos1: Tuple[int, int], pos2: Tuple[int, int]
    ) -> bool:
        """
        Check if path between two positions is collision-free using line interpolation.
        """
        if not self._is_valid_position(grid, pos2):
            return False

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

    def _find_nearby_nodes(self, position: Tuple[int, int]) -> List[RRTStarNode]:
        """Find all nodes within search_radius of position."""
        nearby = []
        for node in self.tree:
            if self._distance(node.position, position) <= self.search_radius:
                nearby.append(node)
        return nearby

    def _choose_best_parent(
        self,
        grid: np.ndarray,
        nearby_nodes: List[RRTStarNode],
        nearest_node: RRTStarNode,
        new_position: Tuple[int, int],
    ) -> RRTStarNode:
        """
        Choose the best parent for new_position from nearby nodes.
        Best parent is the one that minimizes cost to reach new_position.
        """
        best_parent = nearest_node
        min_cost = nearest_node.cost + self._distance(
            nearest_node.position, new_position
        )

        for node in nearby_nodes:
            # Calculate potential cost through this node
            potential_cost = node.cost + self._distance(node.position, new_position)

            # Check if this is better and collision-free
            if potential_cost < min_cost:
                if self._is_collision_free_path(grid, node.position, new_position):
                    best_parent = node
                    min_cost = potential_cost

        return best_parent

    def _rewire(
        self, grid: np.ndarray, nearby_nodes: List[RRTStarNode], new_node: RRTStarNode
    ):
        """
        Rewire tree: check if nearby nodes can be improved by routing through new_node.
        """
        for node in nearby_nodes:
            # Skip if node is parent of new_node
            if node == new_node.parent:
                continue

            # Calculate potential new cost through new_node
            potential_cost = new_node.cost + self._distance(
                new_node.position, node.position
            )

            # If better and collision-free, rewire
            if potential_cost < node.cost:
                if self._is_collision_free_path(grid, new_node.position, node.position):
                    # Update parent and cost
                    old_cost = node.cost
                    node.parent = new_node
                    node.cost = potential_cost
                    self.rewire_count += 1

                    # Propagate cost update to descendants
                    self._update_descendants_cost(node, potential_cost - old_cost)

    def _update_descendants_cost(self, node: RRTStarNode, cost_delta: float):
        """
        Recursively update costs of all descendants after rewiring.
        """
        for child in self.tree:
            if child.parent == node:
                child.cost += cost_delta
                self._update_descendants_cost(child, cost_delta)

    def _is_goal_reached(
        self, position: Tuple[int, int], goal: Tuple[int, int]
    ) -> bool:
        """Check if position is close enough to goal."""
        distance = self._distance(position, goal)
        return distance <= self.goal_tolerance

    def _extract_path(self, goal_node: RRTStarNode) -> List[Tuple[int, int]]:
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
            "rewire_count": self.rewire_count,
        }


def test_rrt_star_basic():
    """Basic test of RRT* algorithm."""
    # Create simple 20x20 grid with obstacle in middle
    grid = np.zeros((20, 20), dtype=int)
    grid[8:12, 8:12] = 1  # Central obstacle

    start = (2, 2)
    goal = (17, 17)

    planner = RRTStarPlanner(
        step_size=5.0,
        max_iterations=1000,
        goal_sample_rate=0.1,
        search_radius=15.0,
        seed=42,
    )

    path = planner.plan(grid, start, goal)

    if path:
        stats = planner.get_statistics()
        print(f"✓ Path found with {len(path)} waypoints")
        print(f"  Nodes explored: {stats['nodes_explored']}")
        print(f"  Rewiring operations: {stats['rewire_count']}")
        print(f"  Planning time: {stats['planning_time']:.4f}s")
        print(f"  Path: {path[:3]} ... {path[-3:]}")
        return True
    else:
        print("✗ No path found")
        return False


if __name__ == "__main__":
    print("RRT* Algorithm Test")
    print("=" * 50)
    test_rrt_star_basic()
