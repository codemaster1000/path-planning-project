"""
RRT Planner Package

This package implements the Rapidly-exploring Random Tree (RRT) algorithm
for path planning in 2D environments.
"""

from .rrt_algorithm import RRTPlanner, RRTNode

__all__ = ["RRTPlanner", "RRTNode"]
__version__ = "1.0.0"
