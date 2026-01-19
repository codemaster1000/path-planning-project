"""
RRT* Planner Package

This package implements the RRT* (RRT-star) algorithm for optimal
sampling-based path planning in 2D environments.
"""

from .rrt_star_algorithm import RRTStarPlanner, RRTStarNode

__all__ = ["RRTStarPlanner", "RRTStarNode"]
__version__ = "1.0.0"
