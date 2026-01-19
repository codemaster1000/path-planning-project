#!/usr/bin/env python3
"""
Test runner for RRT* planner.
"""

import sys
import pytest


def main():
    """Run all tests with pytest."""
    print("=" * 60)
    print("Running RRT* Algorithm Tests")
    print("=" * 60)
    print()

    # Run pytest with verbose output
    exit_code = pytest.main(
        ["test/test_rrt_star_algorithm.py", "-v", "--tb=short", "--color=yes"]
    )

    if exit_code == 0:
        print("\n" + "=" * 60)
        print("✓ All tests passed!")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("✗ Some tests failed")
        print("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
