"""
Test environment generation for path planning.

This module creates various test scenarios with different complexity levels
to evaluate path planning algorithms.
"""

import numpy as np
from typing import List, Tuple, Dict
import json


class Environment:
    """
    Represents a test environment for path planning.

    Attributes:
        name (str): Environment name
        width (int): Grid width
        height (int): Grid height
        grid (np.ndarray): Occupancy grid
        start (Tuple[int, int]): Start position
        goal (Tuple[int, int]): Goal position
        description (str): Environment description
    """

    def __init__(self, name: str, width: int, height: int):
        self.name = name
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width), dtype=np.int8)
        self.start = None
        self.goal = None
        self.description = ""
        self.optimal_length = None  # Known optimal path length if available

    def add_rectangle(self, x: int, y: int, width: int, height: int):
        """Add rectangular obstacle."""
        x_end = min(x + width, self.width)
        y_end = min(y + height, self.height)
        self.grid[y:y_end, x:x_end] = 1

    def add_circle(self, cx: int, cy: int, radius: int):
        """Add circular obstacle."""
        for y in range(self.height):
            for x in range(self.width):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius**2:
                    self.grid[y, x] = 1

    def add_wall(self, x1: int, y1: int, x2: int, y2: int, thickness: int = 1):
        """Add a wall between two points."""
        # Bresenham's line algorithm
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            # Add thickness
            for t in range(-thickness // 2, thickness // 2 + 1):
                if 0 <= y1 + t < self.height and 0 <= x1 < self.width:
                    self.grid[y1 + t, x1] = 1
                if 0 <= y1 < self.height and 0 <= x1 + t < self.width:
                    self.grid[y1, x1 + t] = 1

            if x1 == x2 and y1 == y2:
                break

            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    def set_start_goal(self, start: Tuple[int, int], goal: Tuple[int, int]):
        """Set start and goal positions."""
        self.start = start
        self.goal = goal

    def is_valid(self) -> bool:
        """Check if environment is valid (start/goal not in obstacles)."""
        if self.start is None or self.goal is None:
            return False
        if self.grid[self.start[1], self.start[0]] == 1:
            return False
        if self.grid[self.goal[1], self.goal[0]] == 1:
            return False
        return True

    def get_info(self) -> Dict:
        """Get environment information."""
        obstacle_cells = np.sum(self.grid == 1)
        free_cells = np.sum(self.grid == 0)

        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "start": self.start,
            "goal": self.goal,
            "obstacle_cells": int(obstacle_cells),
            "free_cells": int(free_cells),
            "obstacle_percentage": float(
                obstacle_cells / (self.width * self.height) * 100
            ),
            "description": self.description,
            "optimal_length": self.optimal_length,
        }


def create_empty_environment(width: int = 50, height: int = 50) -> Environment:
    """
    Create an empty environment with no obstacles.
    Simple test case for basic functionality.
    """
    env = Environment("Empty", width, height)
    env.start = (5, height // 2)
    env.goal = (width - 5, height // 2)
    env.description = "Empty environment - straight line path"
    env.optimal_length = width - 10  # Straight line distance
    return env


def create_simple_corridor() -> Environment:
    """
    Environment 1: Simple Corridor
    Straight path with a few obstacles to test basic avoidance.
    """
    env = Environment("Simple Corridor", 100, 50)

    # Add corridor walls
    env.add_rectangle(0, 0, 100, 5)  # Bottom wall
    env.add_rectangle(0, 45, 100, 5)  # Top wall

    # Add a few obstacles in the corridor
    env.add_rectangle(30, 10, 5, 15)  # Obstacle 1
    env.add_rectangle(60, 25, 5, 15)  # Obstacle 2

    env.set_start_goal((10, 25), (90, 25))
    env.description = "Simple corridor with two obstacles"

    return env


def create_maze() -> Environment:
    """
    Environment 2: Maze
    Multiple paths possible, tests global planning quality.
    """
    env = Environment("Maze", 60, 60)

    # Create a simpler, guaranteed-solvable maze
    # Outer walls
    env.add_rectangle(0, 0, 60, 2)  # Bottom
    env.add_rectangle(0, 58, 60, 2)  # Top
    env.add_rectangle(0, 0, 2, 60)  # Left
    env.add_rectangle(58, 0, 2, 60)  # Right

    # Create rooms with doorways
    # Vertical dividers (with gaps/doors)
    env.add_rectangle(20, 2, 2, 25)  # Left wall, door at y=27-32
    env.add_rectangle(20, 33, 2, 25)  # Continue wall

    env.add_rectangle(40, 2, 2, 20)  # Right wall, door at y=22-37
    env.add_rectangle(40, 38, 2, 20)  # Continue wall

    # Horizontal dividers (with gaps/doors)
    env.add_rectangle(2, 20, 15, 2)  # Door at x=17-25
    env.add_rectangle(26, 20, 32, 2)  # Continue wall

    env.add_rectangle(2, 40, 20, 2)  # Door at x=22-42
    env.add_rectangle(43, 40, 15, 2)  # Continue wall

    # Set start and goal in opposite corners but accessible
    env.set_start_goal((5, 5), (53, 53))
    env.description = "Maze with rooms and doorways"

    return env


def create_cluttered_environment() -> Environment:
    """
    Environment 3: Cluttered space with random obstacles.
    Tests algorithm robustness in complex scenarios.
    """
    env = Environment("Cluttered", 100, 100)

    # Add random circular obstacles
    np.random.seed(42)  # For reproducibility
    num_obstacles = 30

    for _ in range(num_obstacles):
        cx = np.random.randint(10, 90)
        cy = np.random.randint(10, 90)
        radius = np.random.randint(3, 8)
        env.add_circle(cx, cy, radius)

    # Clear start and goal areas
    env.grid[5:15, 5:15] = 0
    env.grid[85:95, 85:95] = 0

    env.set_start_goal((10, 10), (90, 90))
    env.description = "Cluttered environment with random circular obstacles"

    return env


def create_narrow_passages() -> Environment:
    """
    Environment 4: Narrow passages.
    Tests ability to find paths through tight spaces.
    """
    env = Environment("Narrow Passages", 100, 60)

    # Create rooms with narrow doorways
    # Room dividers
    env.add_wall(30, 0, 30, 25, 3)
    env.add_wall(30, 35, 30, 60, 3)

    env.add_wall(60, 0, 60, 20, 3)
    env.add_wall(60, 40, 60, 60, 3)

    # Outer walls
    env.add_rectangle(0, 0, 100, 3)
    env.add_rectangle(0, 57, 100, 3)
    env.add_rectangle(0, 0, 3, 60)
    env.add_rectangle(97, 0, 3, 60)

    env.set_start_goal((10, 30), (85, 30))
    env.description = "Rooms with narrow doorways"

    return env


def create_u_shaped_obstacle() -> Environment:
    """
    Environment 5: U-shaped obstacle (bug trap).
    Tests ability to escape local minima.
    """
    env = Environment("U-Shaped Trap", 80, 60)

    # Create U-shape
    env.add_rectangle(30, 10, 3, 40)  # Left side
    env.add_rectangle(30, 10, 20, 3)  # Bottom
    env.add_rectangle(47, 10, 3, 40)  # Right side

    env.set_start_goal((40, 45), (40, 5))
    env.description = "U-shaped obstacle trap"

    return env


def create_all_test_environments() -> List[Environment]:
    """
    Create all test environments.

    Returns:
        List of all test environments
    """
    return [
        create_empty_environment(),
        create_simple_corridor(),
        create_maze(),
        create_cluttered_environment(),
        create_narrow_passages(),
        create_u_shaped_obstacle(),
    ]


def save_environment(env: Environment, filename: str):
    """Save environment to file."""
    data = {"info": env.get_info(), "grid": env.grid.tolist()}
    with open(filename, "w") as f:
        json.dump(data, f, indent=2)


def load_environment(filename: str) -> Environment:
    """Load environment from file."""
    with open(filename, "r") as f:
        data = json.load(f)

    info = data["info"]
    env = Environment(info["name"], info["width"], info["height"])
    env.grid = np.array(data["grid"], dtype=np.int8)
    env.start = tuple(info["start"])
    env.goal = tuple(info["goal"])
    env.description = info["description"]
    env.optimal_length = info.get("optimal_length")

    return env


if __name__ == "__main__":
    # Test environment creation
    print("Creating test environments...")

    environments = create_all_test_environments()

    for env in environments:
        info = env.get_info()
        print(f"\n{info['name']}:")
        print(f"  Size: {info['width']}x{info['height']}")
        print(f"  Obstacles: {info['obstacle_percentage']:.1f}%")
        print(f"  Start: {info['start']}, Goal: {info['goal']}")
        print(f"  Description: {info['description']}")
        print(f"  Valid: {env.is_valid()}")
