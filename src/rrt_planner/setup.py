from setuptools import setup
import os
from glob import glob

package_name = "rrt_planner"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Path Planning Team",
    maintainer_email="your_email@example.com",
    description="RRT path planning algorithm implementation for ROS2",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rrt_node = rrt_planner.rrt_node:main",
            "rrt_demo = rrt_planner.demo:run_rrt_demo",
            "rrt_quickstart = rrt_planner.quickstart:main",
            "rrt_benchmark = rrt_planner.benchmark:main",
            "rrt_test = rrt_planner.run_tests:main",
        ],
    },
)
