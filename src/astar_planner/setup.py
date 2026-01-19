from setuptools import setup
from glob import glob
import os

package_name = "astar_planner"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="nafees",
    maintainer_email="nafees@example.com",
    description="A* path planning algorithm implementation for ROS2",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "astar_node = astar_planner.astar_node:main",
            "astar_demo = astar_planner.demo:main",
            "astar_quickstart = astar_planner.quickstart:main",
            "astar_benchmark = astar_planner.benchmark:main",
        ],
    },
)
