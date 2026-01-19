"""
Unit tests for RRT* algorithm.
"""

import pytest
import numpy as np
from rrt_star_planner.rrt_star_algorithm import RRTStarPlanner, RRTStarNode


class TestRRTStarNode:
    """Test RRTStarNode class."""

    def test_node_creation(self):
        """Test creating an RRT* node."""
        node = RRTStarNode((5, 10))
        assert node.position == (5, 10)
        assert node.parent is None
        assert node.cost == 0.0

    def test_node_with_parent(self):
        """Test node with parent and cost."""
        parent = RRTStarNode((0, 0))
        parent.cost = 0.0

        child = RRTStarNode((3, 4), parent=parent, cost=5.0)
        assert child.position == (3, 4)
        assert child.parent == parent
        assert child.cost == 5.0

    def test_node_cost_calculation(self):
        """Test that cost is correctly set."""
        root = RRTStarNode((0, 0), cost=0.0)

        # Distance from (0,0) to (3,4) is 5.0
        node = RRTStarNode((3, 4), parent=root, cost=5.0)
        assert node.cost == 5.0


class TestRRTStarPlanner:
    """Test RRTStarPlanner class."""

    def test_planner_initialization(self):
        """Test planner initialization."""
        planner = RRTStarPlanner(
            step_size=10.0,
            max_iterations=1000,
            goal_sample_rate=0.1,
            goal_tolerance=5.0,
            search_radius=20.0,
        )

        assert planner.step_size == 10.0
        assert planner.max_iterations == 1000
        assert planner.goal_sample_rate == 0.1
        assert planner.goal_tolerance == 5.0
        assert planner.search_radius == 20.0

    def test_simple_path(self):
        """Test finding path in simple open environment."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (18, 18)

        planner = RRTStarPlanner(step_size=5.0, max_iterations=2000, seed=42)

        path = planner.plan(grid, start, goal)

        assert path is not None
        assert len(path) > 0
        assert path[0] == start
        assert (
            path[-1] == goal
            or np.linalg.norm(np.array(path[-1]) - np.array(goal))
            < planner.goal_tolerance
        )

    def test_path_with_obstacle(self):
        """Test finding path around obstacle."""
        grid = np.zeros((30, 30), dtype=int)
        # Add vertical wall
        grid[10:20, 15] = 1

        start = (5, 5)
        goal = (25, 25)

        planner = RRTStarPlanner(step_size=5.0, max_iterations=3000, seed=42)

        path = planner.plan(grid, start, goal)

        assert path is not None
        # Verify path doesn't go through obstacles
        for pos in path:
            assert grid[pos[0], pos[1]] == 0

    def test_impossible_path(self):
        """Test that planner returns None for impossible paths."""
        grid = np.zeros((20, 20), dtype=int)
        # Completely surround goal
        grid[8:12, 8:12] = 1
        grid[9:11, 9:11] = 0  # Goal is trapped

        start = (2, 2)
        goal = (10, 10)

        planner = RRTStarPlanner(step_size=5.0, max_iterations=1000, seed=42)

        path = planner.plan(grid, start, goal)

        # Should fail to find path
        assert path is None or len(path) == 0

    def test_statistics(self):
        """Test that statistics are tracked correctly."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (18, 18)

        planner = RRTStarPlanner(max_iterations=1000, seed=42)
        path = planner.plan(grid, start, goal)

        stats = planner.get_statistics()

        assert "nodes_explored" in stats
        assert "planning_time" in stats
        assert "tree_size" in stats
        assert "rewire_count" in stats

        assert stats["nodes_explored"] > 0
        assert stats["planning_time"] > 0
        assert stats["tree_size"] > 0
        assert stats["rewire_count"] >= 0

    def test_rewiring_happens(self):
        """Test that rewiring operations occur."""
        grid = np.zeros((30, 30), dtype=int)
        start = (2, 2)
        goal = (28, 28)

        planner = RRTStarPlanner(
            step_size=5.0, max_iterations=2000, search_radius=15.0, seed=42
        )

        path = planner.plan(grid, start, goal)
        stats = planner.get_statistics()

        # Rewiring should happen in open space
        assert stats["rewire_count"] > 0

    def test_find_nearby_nodes(self):
        """Test finding nodes within search radius."""
        planner = RRTStarPlanner(search_radius=10.0, seed=42)

        # Create some nodes
        node1 = RRTStarNode((0, 0))
        node2 = RRTStarNode((5, 0))  # Distance 5
        node3 = RRTStarNode((0, 8))  # Distance 8
        node4 = RRTStarNode((10, 10))  # Distance ~14.14

        planner.nodes = [node1, node2, node3, node4]

        # Find nodes near (0, 0) within radius 10
        nearby = planner._find_nearby_nodes((0, 0))

        # Should find node1, node2, node3 but not node4
        assert len(nearby) == 3
        assert node1 in nearby
        assert node2 in nearby
        assert node3 in nearby
        assert node4 not in nearby

    def test_cost_propagation(self):
        """Test that costs are updated correctly through tree."""
        planner = RRTStarPlanner(seed=42)

        # Create a simple tree
        root = RRTStarNode((0, 0), cost=0.0)
        child1 = RRTStarNode((10, 0), parent=root, cost=10.0)
        child2 = RRTStarNode((20, 0), parent=child1, cost=20.0)

        planner.nodes = [root, child1, child2]

        # Update child1's cost
        child1.cost = 8.0
        planner._update_descendants_cost(child1)

        # child2's cost should be updated (8.0 + 10.0 = 18.0)
        assert child2.cost == 18.0

    def test_deterministic_with_seed(self):
        """Test that same seed produces same result."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (18, 18)

        planner1 = RRTStarPlanner(seed=123, max_iterations=1000)
        path1 = planner1.plan(grid, start, goal)

        planner2 = RRTStarPlanner(seed=123, max_iterations=1000)
        path2 = planner2.plan(grid, start, goal)

        # Paths should be identical with same seed
        assert len(path1) == len(path2)
        for p1, p2 in zip(path1, path2):
            assert p1 == p2

    def test_goal_sampling(self):
        """Test that goal sampling rate is respected."""
        planner = RRTStarPlanner(goal_sample_rate=1.0, seed=42)  # Always sample goal

        grid = np.zeros((20, 20), dtype=int)

        # Sample several points
        samples = []
        for _ in range(10):
            sample = planner._get_random_point(grid, (18, 18))
            samples.append(sample)

        # All samples should be the goal
        assert all(s == (18, 18) for s in samples)


def run_tests():
    """Run all tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()
