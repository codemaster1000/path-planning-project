"""
Unit tests for A* path planning algorithm.

Tests cover:
- Basic functionality
- Edge cases
- Different heuristics
- Obstacle handling
- Path optimality
"""

import pytest
import numpy as np
from astar_planner.astar_algorithm import (
    Node,
    AStarPlanner,
    create_simple_grid,
    add_obstacles,
)


class TestNode:
    """Test Node class."""

    def test_node_creation(self):
        """Test node initialization."""
        node = Node(5, 10, g=3.0, h=7.0)
        assert node.x == 5
        assert node.y == 10
        assert node.g == 3.0
        assert node.h == 7.0
        assert node.f == 10.0

    def test_node_comparison(self):
        """Test node comparison for priority queue."""
        node1 = Node(0, 0, g=5, h=5)
        node2 = Node(1, 1, g=3, h=8)
        assert node1 < node2  # node1.f=10 < node2.f=11

    def test_node_equality(self):
        """Test node equality based on position."""
        node1 = Node(5, 10)
        node2 = Node(5, 10)
        node3 = Node(5, 11)
        assert node1 == node2
        assert node1 != node3

    def test_node_hash(self):
        """Test node hashing for set operations."""
        node1 = Node(5, 10)
        node2 = Node(5, 10)
        node_set = {node1}
        assert node2 in node_set


class TestAStarPlanner:
    """Test A* planner functionality."""

    def setup_method(self):
        """Set up test fixtures."""
        self.planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
        self.grid = create_simple_grid(20, 20)

    def test_planner_initialization(self):
        """Test planner initialization with different configurations."""
        planner1 = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
        assert planner1.allow_diagonal == True
        assert planner1.heuristic_type == "euclidean"

        planner2 = AStarPlanner(allow_diagonal=False, heuristic="manhattan")
        assert planner2.allow_diagonal == False
        assert planner2.heuristic_type == "manhattan"

    def test_set_grid(self):
        """Test grid setting."""
        grid = np.zeros((10, 10))
        self.planner.set_grid(grid)
        assert self.planner.grid is not None
        assert self.planner.grid.shape == (10, 10)

    def test_heuristic_functions(self):
        """Test different heuristic calculations."""
        node1 = Node(0, 0)
        node2 = Node(3, 4)

        # Euclidean distance
        planner_euc = AStarPlanner(heuristic="euclidean")
        h_euc = planner_euc.heuristic(node1, node2)
        assert abs(h_euc - 5.0) < 0.001  # sqrt(3^2 + 4^2) = 5

        # Manhattan distance
        planner_man = AStarPlanner(heuristic="manhattan")
        h_man = planner_man.heuristic(node1, node2)
        assert h_man == 7.0  # |3-0| + |4-0| = 7

        # Octile distance
        planner_oct = AStarPlanner(heuristic="octile")
        h_oct = planner_oct.heuristic(node1, node2)
        assert h_oct > 0  # Should be between Manhattan and Euclidean

    def test_simple_path(self):
        """Test planning a simple straight path."""
        self.planner.set_grid(self.grid)
        start = (0, 0)
        goal = (5, 0)

        path = self.planner.plan(start, goal)

        assert path is not None
        assert len(path) > 0
        assert path[0] == start
        assert path[-1] == goal

    def test_path_around_obstacle(self):
        """Test path planning around obstacle."""
        # Add vertical wall
        self.grid = add_obstacles(self.grid, [(5, 0, 1, 10)])
        self.planner.set_grid(self.grid)

        start = (0, 5)
        goal = (10, 5)

        path = self.planner.plan(start, goal)

        assert path is not None
        assert path[0] == start
        assert path[-1] == goal
        # Verify path doesn't go through obstacle
        for x, y in path:
            assert self.grid[y, x] == 0

    def test_no_path_available(self):
        """Test case where no path exists."""
        # Create barrier dividing grid
        self.grid[:, 10] = 1  # Vertical wall
        self.planner.set_grid(self.grid)

        start = (5, 10)
        goal = (15, 10)

        path = self.planner.plan(start, goal)

        assert path is None

    def test_start_equals_goal(self):
        """Test when start and goal are the same."""
        self.planner.set_grid(self.grid)
        start = goal = (5, 5)

        path = self.planner.plan(start, goal)

        assert path is not None
        assert len(path) == 1
        assert path[0] == start

    def test_diagonal_movement(self):
        """Test diagonal movement when allowed."""
        planner_diag = AStarPlanner(allow_diagonal=True)
        planner_diag.set_grid(self.grid)

        start = (0, 0)
        goal = (5, 5)

        path_diag = planner_diag.plan(start, goal)

        # With diagonal movement, path should be shorter
        planner_no_diag = AStarPlanner(allow_diagonal=False)
        planner_no_diag.set_grid(self.grid)
        path_no_diag = planner_no_diag.plan(start, goal)

        assert len(path_diag) <= len(path_no_diag)

    def test_invalid_start(self):
        """Test with start position in obstacle."""
        self.grid[5, 5] = 1  # Add obstacle
        self.planner.set_grid(self.grid)

        with pytest.raises(ValueError, match="Start position .* is occupied"):
            self.planner.plan((5, 5), (10, 10))

    def test_invalid_goal(self):
        """Test with goal position in obstacle."""
        self.grid[10, 10] = 1  # Add obstacle
        self.planner.set_grid(self.grid)

        with pytest.raises(ValueError, match="Goal position .* is occupied"):
            self.planner.plan((5, 5), (10, 10))

    def test_out_of_bounds_start(self):
        """Test with start position out of bounds."""
        self.planner.set_grid(self.grid)

        with pytest.raises(ValueError, match="Start position .* out of bounds"):
            self.planner.plan((100, 100), (10, 10))

    def test_out_of_bounds_goal(self):
        """Test with goal position out of bounds."""
        self.planner.set_grid(self.grid)

        with pytest.raises(ValueError, match="Goal position .* out of bounds"):
            self.planner.plan((5, 5), (100, 100))

    def test_grid_not_set(self):
        """Test planning without setting grid."""
        planner = AStarPlanner()

        with pytest.raises(ValueError, match="Grid not set"):
            planner.plan((0, 0), (5, 5))

    def test_statistics(self):
        """Test statistics collection."""
        self.planner.set_grid(self.grid)
        path = self.planner.plan((0, 0), (10, 10))

        stats = self.planner.get_statistics()

        assert "nodes_explored" in stats
        assert "computation_time" in stats
        assert "path_length" in stats
        assert "path_cost" in stats

        assert stats["nodes_explored"] > 0
        assert stats["computation_time"] >= 0
        assert stats["path_length"] == len(path)
        assert stats["path_cost"] > 0

    def test_path_continuity(self):
        """Test that path points are adjacent."""
        self.planner.set_grid(self.grid)
        path = self.planner.plan((0, 0), (10, 10))

        for i in range(len(path) - 1):
            x1, y1 = path[i]
            x2, y2 = path[i + 1]
            distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
            # Points should be adjacent (1 or sqrt(2) apart)
            assert distance <= np.sqrt(2) + 0.001

    def test_get_neighbors_4way(self):
        """Test neighbor generation with 4-way connectivity."""
        planner = AStarPlanner(allow_diagonal=False)
        planner.set_grid(self.grid)

        node = Node(5, 5)
        neighbors = planner.get_neighbors(node)

        # Should have 4 neighbors (up, down, left, right)
        assert len(neighbors) == 4

        # All neighbors should have cost 1.0
        for x, y, cost in neighbors:
            assert cost == 1.0

    def test_get_neighbors_8way(self):
        """Test neighbor generation with 8-way connectivity."""
        planner = AStarPlanner(allow_diagonal=True)
        planner.set_grid(self.grid)

        node = Node(5, 5)
        neighbors = planner.get_neighbors(node)

        # Should have 8 neighbors
        assert len(neighbors) == 8

        # Check costs (4 with cost 1.0, 4 with cost sqrt(2))
        costs = [cost for _, _, cost in neighbors]
        assert costs.count(1.0) == 4
        assert costs.count(np.sqrt(2)) == 4

    def test_get_neighbors_boundary(self):
        """Test neighbor generation at grid boundary."""
        planner = AStarPlanner(allow_diagonal=True)
        planner.set_grid(create_simple_grid(10, 10))

        # Corner node
        node = Node(0, 0)
        neighbors = planner.get_neighbors(node)

        # Should have only 3 neighbors at corner
        assert len(neighbors) == 3

    def test_complex_maze(self):
        """Test on complex maze environment."""
        # Create maze
        grid = create_simple_grid(30, 30)
        obstacles = [
            (10, 0, 2, 20),
            (10, 25, 2, 5),
            (20, 10, 2, 20),
        ]
        grid = add_obstacles(grid, obstacles)

        self.planner.set_grid(grid)
        path = self.planner.plan((5, 15), (25, 15))

        assert path is not None
        assert path[0] == (5, 15)
        assert path[-1] == (25, 15)

        # Verify path doesn't go through obstacles
        for x, y in path:
            assert grid[y, x] == 0

    def test_optimal_path_empty_grid(self):
        """Test that path is optimal on empty grid."""
        planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
        planner.set_grid(create_simple_grid(20, 20))

        start = (0, 0)
        goal = (10, 10)

        path = planner.plan(start, goal)
        stats = planner.get_statistics()

        # On empty grid with diagonal movement, optimal path is diagonal
        # Distance should be sqrt(10^2 + 10^2) ≈ 14.14
        expected_cost = np.sqrt(10**2 + 10**2)
        assert abs(stats["path_cost"] - expected_cost) < 0.1


class TestHelperFunctions:
    """Test helper functions."""

    def test_create_simple_grid(self):
        """Test simple grid creation."""
        grid = create_simple_grid(10, 15)
        assert grid.shape == (15, 10)
        assert np.all(grid == 0)

    def test_add_obstacles(self):
        """Test obstacle addition."""
        grid = create_simple_grid(20, 20)
        obstacles = [(5, 5, 3, 4), (10, 10, 2, 2)]
        grid_with_obs = add_obstacles(grid, obstacles)

        # Check obstacles are added
        assert grid_with_obs[5, 5] == 1
        assert grid_with_obs[8, 7] == 1
        assert grid_with_obs[10, 10] == 1

        # Check free space remains
        assert grid_with_obs[0, 0] == 0
        assert grid_with_obs[19, 19] == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
