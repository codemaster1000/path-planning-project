"""
Test runner for RRT planner tests.

This script runs all tests without pytest to avoid conflicts with ROS2.
"""

import sys
import os

# Add parent directory to path to find test module
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from test.test_rrt_algorithm import run_all_tests


if __name__ == "__main__":
    try:
        run_all_tests()
        sys.exit(0)
    except Exception as e:
        print(f"\n✗ Tests failed with error: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
