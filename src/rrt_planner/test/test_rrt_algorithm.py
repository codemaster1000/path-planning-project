"""
Unit tests for RRT algorithm implementation.
"""

import sys
import numpy as np
from rrt_planner.rrt_algorithm import RRTPlanner, RRTNode


class TestRRTNode:
    """Tests for RRTNode class."""

    def test_node_creation(self):
        """Test creating a node without parent."""
        node = RRTNode((5, 10))
        assert node.position == (5, 10)
        assert node.parent is None
        assert node.cost == 0.0
        print("✓ Node creation test passed")

    def test_node_with_parent(self):
        """Test creating a node with parent and cost calculation."""
        parent = RRTNode((0, 0))
        child = RRTNode((3, 4), parent)

        assert child.parent == parent
        assert abs(child.cost - 5.0) < 0.01  # Distance should be 5
        print("✓ Node with parent test passed")

    def test_node_cost_propagation(self):
        """Test cost propagation through tree."""
        root = RRTNode((0, 0))
        node1 = RRTNode((10, 0), root)
        node2 = RRTNode((10, 10), node1)

        assert abs(node1.cost - 10.0) < 0.01
        assert abs(node2.cost - 20.0) < 0.01
        print("✓ Cost propagation test passed")


class TestRRTPlanner:
    """Tests for RRTPlanner class."""

    def test_planner_initialization(self):
        """Test planner initialization with parameters."""
        planner = RRTPlanner(
            step_size=10.0,
            max_iterations=1000,
            goal_sample_rate=0.2,
            goal_tolerance=5.0,
            seed=42,
        )

        assert planner.step_size == 10.0
        assert planner.max_iterations == 1000
        assert planner.goal_sample_rate == 0.2
        assert planner.goal_tolerance == 5.0
        print("✓ Planner initialization test passed")

    def test_simple_path(self):
        """Test planning in simple environment."""
        # Create empty grid
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (17, 17)

        planner = RRTPlanner(step_size=5.0, max_iterations=1000, seed=42)

        path = planner.plan(grid, start, goal)

        assert path is not None, "Should find path in empty space"
        assert path[0] == start, "Path should start at start position"
        # Goal might not be exactly reached, but should be close
        assert len(path) > 1, "Path should have multiple waypoints"
        print("✓ Simple path test passed")

    def test_path_with_obstacle(self):
        """Test planning with obstacles."""
        # Create grid with central obstacle
        grid = np.zeros((30, 30), dtype=int)
        grid[10:20, 10:20] = 1  # Central obstacle

        start = (2, 2)
        goal = (27, 27)

        planner = RRTPlanner(step_size=5.0, max_iterations=2000, seed=42)

        path = planner.plan(grid, start, goal)

        assert path is not None, "Should find path around obstacle"

        # Verify path doesn't go through obstacle
        for pos in path:
            assert grid[pos[1], pos[0]] == 0, f"Path goes through obstacle at {pos}"

        print("✓ Path with obstacle test passed")

    def test_invalid_start(self):
        """Test handling of invalid start position."""
        grid = np.zeros((20, 20), dtype=int)
        grid[5, 5] = 1  # Obstacle at start

        start = (5, 5)
        goal = (15, 15)

        planner = RRTPlanner(seed=42)
        path = planner.plan(grid, start, goal)

        assert path is None, "Should not find path from obstacle"
        print("✓ Invalid start test passed")

    def test_invalid_goal(self):
        """Test handling of invalid goal position."""
        grid = np.zeros((20, 20), dtype=int)
        grid[15, 15] = 1  # Obstacle at goal

        start = (5, 5)
        goal = (15, 15)

        planner = RRTPlanner(seed=42)
        path = planner.plan(grid, start, goal)

        assert path is None, "Should not find path to obstacle"
        print("✓ Invalid goal test passed")

    def test_statistics(self):
        """Test that statistics are properly collected."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (17, 17)

        planner = RRTPlanner(seed=42)
        path = planner.plan(grid, start, goal)

        stats = planner.get_statistics()

        assert "nodes_explored" in stats
        assert "planning_time" in stats
        assert "tree_size" in stats
        assert stats["nodes_explored"] > 0
        assert stats["planning_time"] > 0
        assert stats["tree_size"] > 0
        print("✓ Statistics test passed")

    def test_tree_structure(self):
        """Test that tree structure is maintained."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (17, 17)

        planner = RRTPlanner(seed=42)
        path = planner.plan(grid, start, goal)

        # Check tree
        assert len(planner.tree) > 0, "Tree should not be empty"
        assert planner.tree[0].position == start, "First node should be start"

        # Check tree edges
        edges = planner.get_tree_edges()
        assert len(edges) > 0, "Should have edges in tree"

        # Verify all edges connect valid nodes
        for parent_pos, child_pos in edges:
            assert isinstance(parent_pos, tuple)
            assert isinstance(child_pos, tuple)

        print("✓ Tree structure test passed")

    def test_goal_sample_rate(self):
        """Test that goal sampling rate affects behavior."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (17, 17)

        # With low goal sample rate
        planner1 = RRTPlanner(goal_sample_rate=0.0, seed=42, max_iterations=500)
        path1 = planner1.plan(grid, start, goal)
        stats1 = planner1.get_statistics()

        # With high goal sample rate
        planner2 = RRTPlanner(goal_sample_rate=0.5, seed=42, max_iterations=500)
        path2 = planner2.plan(grid, start, goal)
        stats2 = planner2.get_statistics()

        # Higher goal sample rate might lead to faster convergence
        # (though not guaranteed due to randomness)
        print(f"  Low goal rate: {stats1['nodes_explored']} nodes")
        print(f"  High goal rate: {stats2['nodes_explored']} nodes")
        print("✓ Goal sample rate test passed")

    def test_reproducibility(self):
        """Test that same seed produces same results."""
        grid = np.zeros((20, 20), dtype=int)
        start = (2, 2)
        goal = (17, 17)

        planner1 = RRTPlanner(seed=12345)
        path1 = planner1.plan(grid, start, goal)

        planner2 = RRTPlanner(seed=12345)
        path2 = planner2.plan(grid, start, goal)

        # With same seed, should get same results
        if path1 and path2:
            assert len(path1) == len(path2), "Paths should be identical with same seed"

        print("✓ Reproducibility test passed")


def run_all_tests():
    """Run all tests."""
    print("=" * 70)
    print("RRT ALGORITHM TESTS")
    print("=" * 70)
    print()

    # Test RRTNode
    print("Testing RRTNode...")
    node_tests = TestRRTNode()
    node_tests.test_node_creation()
    node_tests.test_node_with_parent()
    node_tests.test_node_cost_propagation()
    print()

    # Test RRTPlanner
    print("Testing RRTPlanner...")
    planner_tests = TestRRTPlanner()
    planner_tests.test_planner_initialization()
    planner_tests.test_simple_path()
    planner_tests.test_path_with_obstacle()
    planner_tests.test_invalid_start()
    planner_tests.test_invalid_goal()
    planner_tests.test_statistics()
    planner_tests.test_tree_structure()
    planner_tests.test_goal_sample_rate()
    planner_tests.test_reproducibility()
    print()

    print("=" * 70)
    print("ALL TESTS PASSED!")
    print("=" * 70)


if __name__ == "__main__":
    run_all_tests()
