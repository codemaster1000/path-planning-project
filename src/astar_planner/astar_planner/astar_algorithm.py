"""
A* Path Planning Algorithm Implementation

This module implements the A* pathfinding algorithm for grid-based navigation.
A* is a complete and optimal algorithm that uses both actual cost (g) and
heuristic estimated cost (h) to find the shortest path.

Key Features:
- Guaranteed to find optimal path (if one exists)
- Efficient with good heuristics
- Works on 2D occupancy grids
- Supports 4-way and 8-way connectivity

Mathematical Foundation:
f(n) = g(n) + h(n)
where:
- g(n): actual cost from start to node n
- h(n): heuristic estimated cost from n to goal
- f(n): total estimated cost through node n
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Set
import time


class Node:
    """
    Represents a node in the A* search tree.

    Attributes:
        x (int): X-coordinate in grid
        y (int): Y-coordinate in grid
        g (float): Actual cost from start to this node
        h (float): Heuristic estimated cost to goal
        f (float): Total cost (g + h)
        parent (Optional[Node]): Parent node in the path
    """

    def __init__(self, x: int, y: int, g: float = 0, h: float = 0, parent=None):
        self.x = x
        self.y = y
        self.g = g
        self.h = h
        self.f = g + h
        self.parent = parent

    def __lt__(self, other):
        """Comparison for priority queue (heap)."""
        return self.f < other.f

    def __eq__(self, other):
        """Check if two nodes are at the same position."""
        return self.x == other.x and self.y == other.y

    def __hash__(self):
        """Hash function for set operations."""
        return hash((self.x, self.y))

    def __repr__(self):
        return f"Node({self.x}, {self.y}, f={self.f:.2f})"


class AStarPlanner:
    """
    A* Path Planning Algorithm Implementation.

    This planner finds the optimal path from start to goal on a 2D occupancy grid
    using the A* search algorithm with configurable heuristics and connectivity.

    Attributes:
        allow_diagonal (bool): Enable 8-way connectivity (diagonal moves)
        heuristic (str): Heuristic function ('euclidean', 'manhattan', 'octile')
        grid (np.ndarray): 2D occupancy grid (0=free, 1=occupied)
    """

    def __init__(self, allow_diagonal: bool = True, heuristic: str = "euclidean"):
        """
        Initialize A* planner.

        Args:
            allow_diagonal: If True, allows diagonal movement (8-way connectivity)
            heuristic: Heuristic function to use ('euclidean', 'manhattan', 'octile')
        """
        self.allow_diagonal = allow_diagonal
        self.heuristic_type = heuristic
        self.grid = None

        # Statistics
        self.nodes_explored = 0
        self.computation_time = 0.0
        self.path_length = 0.0
        self.path_cost = 0.0

    def set_grid(self, grid: np.ndarray):
        """
        Set the occupancy grid for planning.

        Args:
            grid: 2D numpy array where 0=free space, 1=obstacle
        """
        self.grid = grid.copy()

    def heuristic(self, node: Node, goal: Node) -> float:
        """
        Calculate heuristic cost from node to goal.

        Args:
            node: Current node
            goal: Goal node

        Returns:
            Estimated cost from node to goal
        """
        dx = abs(node.x - goal.x)
        dy = abs(node.y - goal.y)

        if self.heuristic_type == "manhattan":
            # Manhattan distance (L1 norm) - good for 4-way movement
            return dx + dy
        elif self.heuristic_type == "octile":
            # Octile distance - optimal for 8-way movement with unit cost
            # Allows diagonal moves with cost sqrt(2)
            D = 1.0  # cost of straight move
            D2 = np.sqrt(2)  # cost of diagonal move
            return D * (dx + dy) + (D2 - 2 * D) * min(dx, dy)
        else:  # euclidean (default)
            # Euclidean distance (L2 norm)
            return np.sqrt(dx**2 + dy**2)

    def get_neighbors(self, node: Node) -> List[Tuple[int, int, float]]:
        """
        Get valid neighbor cells with movement costs.

        Args:
            node: Current node

        Returns:
            List of tuples (x, y, cost) for valid neighbors
        """
        neighbors = []

        # 4-way connectivity (up, down, left, right)
        moves_4way = [
            (0, 1, 1.0),  # up
            (0, -1, 1.0),  # down
            (1, 0, 1.0),  # right
            (-1, 0, 1.0),  # left
        ]

        # 8-way connectivity (includes diagonals)
        moves_8way = moves_4way + [
            (1, 1, np.sqrt(2)),  # up-right
            (1, -1, np.sqrt(2)),  # down-right
            (-1, 1, np.sqrt(2)),  # up-left
            (-1, -1, np.sqrt(2)),  # down-left
        ]

        moves = moves_8way if self.allow_diagonal else moves_4way

        for dx, dy, cost in moves:
            new_x = node.x + dx
            new_y = node.y + dy

            # Check if within grid bounds
            if 0 <= new_x < self.grid.shape[1] and 0 <= new_y < self.grid.shape[0]:
                # Check if cell is not occupied
                if self.grid[new_y, new_x] == 0:
                    neighbors.append((new_x, new_y, cost))

        return neighbors

    def reconstruct_path(self, goal_node: Node) -> List[Tuple[int, int]]:
        """
        Reconstruct path from goal to start by following parent pointers.

        Args:
            goal_node: The goal node with parent chain

        Returns:
            List of (x, y) coordinates from start to goal
        """
        path = []
        current = goal_node

        while current is not None:
            path.append((current.x, current.y))
            current = current.parent

        path.reverse()
        return path

    def plan(
        self, start: Tuple[int, int], goal: Tuple[int, int]
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Find optimal path from start to goal using A* algorithm.

        Algorithm:
        1. Initialize open list with start node
        2. While open list is not empty:
           a. Pop node with lowest f-cost
           b. If goal reached, reconstruct and return path
           c. For each valid neighbor:
              - Calculate g, h, f costs
              - Add to open list if not visited or better path found
        3. Return None if no path exists

        Args:
            start: Starting position (x, y)
            goal: Goal position (x, y)

        Returns:
            List of waypoints from start to goal, or None if no path exists
        """
        if self.grid is None:
            raise ValueError("Grid not set. Call set_grid() first.")

        start_time = time.time()
        self.nodes_explored = 0

        # Validate start and goal
        start_x, start_y = start
        goal_x, goal_y = goal

        if not (
            0 <= start_x < self.grid.shape[1] and 0 <= start_y < self.grid.shape[0]
        ):
            raise ValueError(f"Start position {start} out of bounds")
        if not (0 <= goal_x < self.grid.shape[1] and 0 <= goal_y < self.grid.shape[0]):
            raise ValueError(f"Goal position {goal} out of bounds")
        if self.grid[start_y, start_x] == 1:
            raise ValueError(f"Start position {start} is occupied")
        if self.grid[goal_y, goal_x] == 1:
            raise ValueError(f"Goal position {goal} is occupied")

        # Initialize start and goal nodes
        start_node = Node(start_x, start_y, g=0)
        goal_node = Node(goal_x, goal_y)
        start_node.h = self.heuristic(start_node, goal_node)
        start_node.f = start_node.g + start_node.h

        # Open list (priority queue) and closed set
        open_list = []
        heapq.heappush(open_list, start_node)
        closed_set: Set[Tuple[int, int]] = set()

        # Track best g-cost to each position
        g_costs = {(start_x, start_y): 0}

        # A* main loop
        while open_list:
            # Get node with lowest f-cost
            current = heapq.heappop(open_list)
            self.nodes_explored += 1

            # Check if goal reached
            if current.x == goal_x and current.y == goal_y:
                path = self.reconstruct_path(current)
                self.computation_time = time.time() - start_time
                self.path_length = len(path)
                self.path_cost = current.g
                return path

            # Mark as explored
            closed_set.add((current.x, current.y))

            # Explore neighbors
            for neighbor_x, neighbor_y, move_cost in self.get_neighbors(current):
                # Skip if already explored
                if (neighbor_x, neighbor_y) in closed_set:
                    continue

                # Calculate costs
                tentative_g = current.g + move_cost

                # Check if this is a better path to this neighbor
                neighbor_pos = (neighbor_x, neighbor_y)
                if neighbor_pos in g_costs and tentative_g >= g_costs[neighbor_pos]:
                    continue

                # Create neighbor node
                neighbor_node = Node(
                    neighbor_x, neighbor_y, g=tentative_g, parent=current
                )
                neighbor_node.h = self.heuristic(neighbor_node, goal_node)
                neighbor_node.f = neighbor_node.g + neighbor_node.h

                # Update best g-cost and add to open list
                g_costs[neighbor_pos] = tentative_g
                heapq.heappush(open_list, neighbor_node)

        # No path found
        self.computation_time = time.time() - start_time
        return None

    def get_statistics(self) -> dict:
        """
        Get planning statistics from last run.

        Returns:
            Dictionary containing:
                - nodes_explored: Number of nodes expanded
                - computation_time: Time taken in seconds
                - path_length: Number of waypoints in path
                - path_cost: Total cost of path
        """
        return {
            "nodes_explored": self.nodes_explored,
            "computation_time": self.computation_time,
            "path_length": self.path_length,
            "path_cost": self.path_cost,
        }


def create_simple_grid(width: int, height: int) -> np.ndarray:
    """
    Create a simple empty grid for testing.

    Args:
        width: Grid width
        height: Grid height

    Returns:
        Empty occupancy grid
    """
    return np.zeros((height, width), dtype=np.int8)


def add_obstacles(
    grid: np.ndarray, obstacles: List[Tuple[int, int, int, int]]
) -> np.ndarray:
    """
    Add rectangular obstacles to grid.

    Args:
        grid: Occupancy grid
        obstacles: List of (x, y, width, height) rectangles

    Returns:
        Grid with obstacles added
    """
    grid = grid.copy()
    for x, y, w, h in obstacles:
        x_end = min(x + w, grid.shape[1])
        y_end = min(y + h, grid.shape[0])
        grid[y:y_end, x:x_end] = 1
    return grid


if __name__ == "__main__":
    # Simple test
    print("Testing A* Planner...")

    # Create a simple test grid
    grid = create_simple_grid(20, 20)

    # Add some obstacles
    grid = add_obstacles(
        grid,
        [
            (5, 5, 3, 10),  # Vertical wall
            (12, 5, 3, 10),  # Another vertical wall
        ],
    )

    # Create planner and plan path
    planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
    planner.set_grid(grid)

    start = (2, 10)
    goal = (17, 10)

    path = planner.plan(start, goal)

    if path:
        print(f"✓ Path found with {len(path)} waypoints")
        stats = planner.get_statistics()
        print(f"  Nodes explored: {stats['nodes_explored']}")
        print(f"  Computation time: {stats['computation_time']:.4f}s")
        print(f"  Path cost: {stats['path_cost']:.2f}")
    else:
        print("✗ No path found")
