#!/usr/bin/env python3
"""
Simple test runner for A* algorithm (without pytest to avoid ROS conflicts)
"""

import sys
import traceback
from astar_planner.astar_algorithm import (
    AStarPlanner,
    Node,
    create_simple_grid,
    add_obstacles,
)
import numpy as np


def run_test(test_name, test_func):
    """Run a single test and report results."""
    try:
        test_func()
        print(f"✓ {test_name}")
        return True
    except AssertionError as e:
        print(f"✗ {test_name}")
        print(f"  AssertionError: {e}")
        return False
    except Exception as e:
        print(f"✗ {test_name}")
        print(f"  Error: {e}")
        traceback.print_exc()
        return False


def test_node_creation():
    node = Node(5, 10, g=3.0, h=7.0)
    assert node.x == 5
    assert node.y == 10
    assert node.g == 3.0
    assert node.h == 7.0
    assert node.f == 10.0


def test_node_comparison():
    node1 = Node(0, 0, g=5, h=5)
    node2 = Node(1, 1, g=3, h=8)
    assert node1 < node2


def test_planner_initialization():
    planner = AStarPlanner(allow_diagonal=True, heuristic="euclidean")
    assert planner.allow_diagonal == True
    assert planner.heuristic_type == "euclidean"


def test_simple_path():
    planner = AStarPlanner()
    grid = create_simple_grid(20, 20)
    planner.set_grid(grid)

    start = (0, 0)
    goal = (5, 0)
    path = planner.plan(start, goal)

    assert path is not None
    assert len(path) > 0
    assert path[0] == start
    assert path[-1] == goal


def test_path_around_obstacle():
    planner = AStarPlanner()
    grid = create_simple_grid(20, 20)
    grid = add_obstacles(grid, [(5, 0, 1, 10)])
    planner.set_grid(grid)

    start = (0, 5)
    goal = (10, 5)
    path = planner.plan(start, goal)

    assert path is not None
    assert path[0] == start
    assert path[-1] == goal
    # Verify path doesn't go through obstacle
    for x, y in path:
        assert grid[y, x] == 0


def test_no_path_available():
    planner = AStarPlanner()
    grid = create_simple_grid(20, 20)
    grid[:, 10] = 1  # Vertical wall
    planner.set_grid(grid)

    start = (5, 10)
    goal = (15, 10)
    path = planner.plan(start, goal)

    assert path is None


def test_diagonal_movement():
    planner_diag = AStarPlanner(allow_diagonal=True)
    grid = create_simple_grid(20, 20)
    planner_diag.set_grid(grid)

    start = (0, 0)
    goal = (5, 5)
    path_diag = planner_diag.plan(start, goal)

    planner_no_diag = AStarPlanner(allow_diagonal=False)
    planner_no_diag.set_grid(grid)
    path_no_diag = planner_no_diag.plan(start, goal)

    assert len(path_diag) <= len(path_no_diag)


def test_heuristic_functions():
    node1 = Node(0, 0)
    node2 = Node(3, 4)

    planner_euc = AStarPlanner(heuristic="euclidean")
    h_euc = planner_euc.heuristic(node1, node2)
    assert abs(h_euc - 5.0) < 0.001

    planner_man = AStarPlanner(heuristic="manhattan")
    h_man = planner_man.heuristic(node1, node2)
    assert h_man == 7.0


def test_statistics():
    planner = AStarPlanner()
    grid = create_simple_grid(20, 20)
    planner.set_grid(grid)
    path = planner.plan((0, 0), (10, 10))

    stats = planner.get_statistics()
    assert "nodes_explored" in stats
    assert "computation_time" in stats
    assert "path_length" in stats
    assert "path_cost" in stats
    assert stats["nodes_explored"] > 0
    assert stats["path_length"] == len(path)


def test_path_continuity():
    planner = AStarPlanner()
    grid = create_simple_grid(20, 20)
    planner.set_grid(grid)
    path = planner.plan((0, 0), (10, 10))

    for i in range(len(path) - 1):
        x1, y1 = path[i]
        x2, y2 = path[i + 1]
        distance = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        assert distance <= np.sqrt(2) + 0.001


def main():
    print("\n" + "=" * 70)
    print(" A* Algorithm Test Suite".center(70))
    print("=" * 70 + "\n")

    tests = [
        ("Node Creation", test_node_creation),
        ("Node Comparison", test_node_comparison),
        ("Planner Initialization", test_planner_initialization),
        ("Simple Path", test_simple_path),
        ("Path Around Obstacle", test_path_around_obstacle),
        ("No Path Available", test_no_path_available),
        ("Diagonal Movement", test_diagonal_movement),
        ("Heuristic Functions", test_heuristic_functions),
        ("Statistics Collection", test_statistics),
        ("Path Continuity", test_path_continuity),
    ]

    passed = 0
    failed = 0

    for test_name, test_func in tests:
        if run_test(test_name, test_func):
            passed += 1
        else:
            failed += 1

    print("\n" + "=" * 70)
    print(f"\nResults: {passed} passed, {failed} failed out of {len(tests)} tests")

    if failed == 0:
        print("✓ All tests passed!")
        print("=" * 70 + "\n")
        return 0
    else:
        print("✗ Some tests failed")
        print("=" * 70 + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
