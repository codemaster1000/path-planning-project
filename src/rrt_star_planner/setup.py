from setuptools import setup, find_packages
import os
from glob import glob

package_name = "rrt_star_planner"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Nafees",
    maintainer_email="nafees@example.com",
    description="RRT* (RRT-Star) path planning algorithm with tree optimization",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "rrt_star_node = rrt_star_planner.rrt_star_node:main",
            "rrt_star_demo = rrt_star_planner.demo:main",
            "rrt_star_quickstart = rrt_star_planner.quickstart:main",
            "rrt_star_benchmark = rrt_star_planner.benchmark:main",
        ],
    },
)
