"""
Unit tests for test environments.
"""

import pytest
import numpy as np
from astar_planner.environments import (
    Environment,
    create_empty_environment,
    create_simple_corridor,
    create_maze,
    create_cluttered_environment,
    create_narrow_passages,
    create_u_shaped_obstacle,
    create_all_test_environments,
)


class TestEnvironment:
    """Test Environment class."""

    def test_environment_creation(self):
        """Test basic environment creation."""
        env = Environment("Test", 50, 50)
        assert env.name == "Test"
        assert env.width == 50
        assert env.height == 50
        assert env.grid.shape == (50, 50)
        assert np.all(env.grid == 0)

    def test_add_rectangle(self):
        """Test adding rectangular obstacle."""
        env = Environment("Test", 20, 20)
        env.add_rectangle(5, 5, 3, 4)

        # Check obstacle is added
        assert env.grid[5, 5] == 1
        assert env.grid[8, 7] == 1

        # Check boundaries
        assert env.grid[4, 5] == 0
        assert env.grid[9, 8] == 0

    def test_add_circle(self):
        """Test adding circular obstacle."""
        env = Environment("Test", 30, 30)
        env.add_circle(15, 15, 5)

        # Check center is occupied
        assert env.grid[15, 15] == 1

        # Check points on circle
        assert env.grid[15, 20] == 1  # radius away

        # Check points outside circle are free
        assert env.grid[15, 22] == 0

    def test_set_start_goal(self):
        """Test setting start and goal."""
        env = Environment("Test", 20, 20)
        env.set_start_goal((5, 5), (15, 15))

        assert env.start == (5, 5)
        assert env.goal == (15, 15)

    def test_is_valid(self):
        """Test environment validation."""
        env = Environment("Test", 20, 20)

        # No start/goal set
        assert not env.is_valid()

        # Set valid start/goal
        env.set_start_goal((5, 5), (15, 15))
        assert env.is_valid()

        # Start in obstacle
        env.grid[5, 5] = 1
        assert not env.is_valid()

        # Fix start, goal in obstacle
        env.grid[5, 5] = 0
        env.grid[15, 15] = 1
        assert not env.is_valid()

    def test_get_info(self):
        """Test getting environment information."""
        env = Environment("Test", 20, 20)
        env.add_rectangle(5, 5, 5, 5)
        env.set_start_goal((0, 0), (19, 19))
        env.description = "Test environment"

        info = env.get_info()

        assert info["name"] == "Test"
        assert info["width"] == 20
        assert info["height"] == 20
        assert info["start"] == (0, 0)
        assert info["goal"] == (19, 19)
        assert info["obstacle_cells"] == 25
        assert info["free_cells"] == 375
        assert info["description"] == "Test environment"


class TestPredefinedEnvironments:
    """Test predefined environment creation."""

    def test_empty_environment(self):
        """Test empty environment."""
        env = create_empty_environment(50, 50)

        assert env.name == "Empty"
        assert env.width == 50
        assert env.height == 50
        assert env.is_valid()
        assert np.sum(env.grid) == 0  # No obstacles

    def test_simple_corridor(self):
        """Test simple corridor environment."""
        env = create_simple_corridor()

        assert env.name == "Simple Corridor"
        assert env.is_valid()
        assert env.start is not None
        assert env.goal is not None

        # Should have some obstacles
        assert np.sum(env.grid) > 0

    def test_maze(self):
        """Test maze environment."""
        env = create_maze()

        assert env.name == "Maze"
        assert env.is_valid()
        assert env.start is not None
        assert env.goal is not None

        # Should have significant obstacles
        info = env.get_info()
        assert info["obstacle_percentage"] > 10

    def test_cluttered_environment(self):
        """Test cluttered environment."""
        env = create_cluttered_environment()

        assert env.name == "Cluttered"
        assert env.is_valid()

        # Should have many obstacles
        info = env.get_info()
        assert info["obstacle_cells"] > 100

    def test_narrow_passages(self):
        """Test narrow passages environment."""
        env = create_narrow_passages()

        assert env.name == "Narrow Passages"
        assert env.is_valid()

        # Should have walls
        assert np.sum(env.grid) > 50

    def test_u_shaped_obstacle(self):
        """Test U-shaped obstacle environment."""
        env = create_u_shaped_obstacle()

        assert env.name == "U-Shaped Trap"
        assert env.is_valid()

        # Check U-shape exists
        assert np.sum(env.grid) > 30

    def test_all_environments_valid(self):
        """Test that all standard environments are valid."""
        envs = create_all_test_environments()

        assert len(envs) > 0

        for env in envs:
            assert env.is_valid(), f"Environment {env.name} is not valid"
            assert env.start is not None
            assert env.goal is not None
            assert env.width > 0
            assert env.height > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
