"""
RRT ROS2 Node

This node provides ROS2 integration for the RRT path planning algorithm.
It subscribes to map and goal topics and publishes planned paths.
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
import numpy as np
from typing import Optional, Tuple

from .rrt_algorithm import RRTPlanner


class RRTNode(Node):
    """
    ROS2 node for RRT path planning.

    Subscribes to:
        - /map: OccupancyGrid message with the environment map
        - /goal_pose: PoseStamped message with goal position

    Publishes:
        - /rrt_path: Path message with planned waypoints
        - /rrt_tree: MarkerArray for visualization of RRT tree
        - /rrt_path_markers: Marker for path visualization
    """

    def __init__(self):
        super().__init__("rrt_planner_node")

        # Declare parameters
        self.declare_parameter("step_size", 10.0)
        self.declare_parameter("max_iterations", 5000)
        self.declare_parameter("goal_sample_rate", 0.1)
        self.declare_parameter("goal_tolerance", 5.0)
        self.declare_parameter("seed", -1)  # -1 means no seed

        # Get parameters
        step_size = self.get_parameter("step_size").value
        max_iterations = self.get_parameter("max_iterations").value
        goal_sample_rate = self.get_parameter("goal_sample_rate").value
        goal_tolerance = self.get_parameter("goal_tolerance").value
        seed_value = self.get_parameter("seed").value
        seed = None if seed_value < 0 else seed_value

        # Initialize RRT planner
        self.planner = RRTPlanner(
            step_size=step_size,
            max_iterations=max_iterations,
            goal_sample_rate=goal_sample_rate,
            goal_tolerance=goal_tolerance,
            seed=seed,
        )

        # Subscribers
        self.map_sub = self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, 10
        )

        self.goal_sub = self.create_subscription(
            PoseStamped, "/goal_pose", self.goal_callback, 10
        )

        # Publishers
        self.path_pub = self.create_publisher(Path, "/rrt_path", 10)
        self.tree_pub = self.create_publisher(MarkerArray, "/rrt_tree", 10)
        self.path_marker_pub = self.create_publisher(Marker, "/rrt_path_markers", 10)

        # State
        self.grid = None
        self.map_info = None
        self.start_position = (0, 0)  # Will be set from robot position or parameter

        self.get_logger().info("RRT planner node initialized")
        self.get_logger().info(
            f"Parameters: step_size={step_size}, max_iter={max_iterations}, "
            f"goal_sample_rate={goal_sample_rate}, tolerance={goal_tolerance}"
        )

    def map_callback(self, msg: OccupancyGrid):
        """Process incoming map message."""
        self.map_info = msg.info

        # Convert OccupancyGrid to numpy array
        width = msg.info.width
        height = msg.info.height

        # Reshape and convert: unknown (-1) and occupied (>50) become obstacles (1)
        grid_data = np.array(msg.data).reshape((height, width))
        self.grid = np.where((grid_data < 0) | (grid_data > 50), 1, 0)

        self.get_logger().info(f"Map received: {width}x{height}")

    def goal_callback(self, msg: PoseStamped):
        """Process incoming goal message and plan path."""
        if self.grid is None:
            self.get_logger().warn("No map received yet, cannot plan path")
            return

        # Convert goal from world coordinates to grid coordinates
        goal_grid = self.world_to_grid(msg.pose.position.x, msg.pose.position.y)

        self.get_logger().info(
            f"Goal received: world=({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}), "
            f"grid={goal_grid}"
        )

        # Plan path
        path = self.planner.plan(self.grid, self.start_position, goal_grid)

        if path is not None:
            stats = self.planner.get_statistics()
            self.get_logger().info(f"Path found with {len(path)} waypoints")
            self.get_logger().info(
                f'Statistics: nodes={stats["nodes_explored"]}, '
                f'time={stats["planning_time"]:.4f}s, '
                f'tree_size={stats["tree_size"]}'
            )

            # Publish path
            self.publish_path(path, msg.header.frame_id)

            # Publish tree visualization
            self.publish_tree_visualization(msg.header.frame_id)

            # Publish path markers
            self.publish_path_markers(path, msg.header.frame_id)
        else:
            self.get_logger().error("Failed to find path")

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates to grid coordinates."""
        if self.map_info is None:
            return (0, 0)

        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y
        resolution = self.map_info.resolution

        grid_x = int((x - origin_x) / resolution)
        grid_y = int((y - origin_y) / resolution)

        return (grid_x, grid_y)

    def grid_to_world(self, grid_x: int, grid_y: int) -> Tuple[float, float]:
        """Convert grid coordinates to world coordinates."""
        if self.map_info is None:
            return (0.0, 0.0)

        origin_x = self.map_info.origin.position.x
        origin_y = self.map_info.origin.position.y
        resolution = self.map_info.resolution

        world_x = origin_x + (grid_x + 0.5) * resolution
        world_y = origin_y + (grid_y + 0.5) * resolution

        return (world_x, world_y)

    def publish_path(self, path: list, frame_id: str):
        """Publish path as Path message."""
        path_msg = Path()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = frame_id

        for grid_pos in path:
            world_pos = self.grid_to_world(grid_pos[0], grid_pos[1])

            pose = PoseStamped()
            pose.header = path_msg.header
            pose.pose.position.x = world_pos[0]
            pose.pose.position.y = world_pos[1]
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0

            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)

    def publish_tree_visualization(self, frame_id: str):
        """Publish RRT tree as MarkerArray for visualization."""
        marker_array = MarkerArray()
        edges = self.planner.get_tree_edges()

        # Create line list marker for tree edges
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = frame_id
        marker.ns = "rrt_tree"
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.05  # Line width
        marker.color.r = 0.5
        marker.color.g = 0.5
        marker.color.b = 1.0
        marker.color.a = 0.5

        for parent_pos, child_pos in edges:
            parent_world = self.grid_to_world(parent_pos[0], parent_pos[1])
            child_world = self.grid_to_world(child_pos[0], child_pos[1])

            # Add parent point
            p1 = Point()
            p1.x = parent_world[0]
            p1.y = parent_world[1]
            p1.z = 0.0
            marker.points.append(p1)

            # Add child point
            p2 = Point()
            p2.x = child_world[0]
            p2.y = child_world[1]
            p2.z = 0.0
            marker.points.append(p2)

        marker_array.markers.append(marker)
        self.tree_pub.publish(marker_array)

    def publish_path_markers(self, path: list, frame_id: str):
        """Publish path as line strip marker."""
        marker = Marker()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = frame_id
        marker.ns = "rrt_path"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.1  # Line width
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 1.0

        for grid_pos in path:
            world_pos = self.grid_to_world(grid_pos[0], grid_pos[1])

            p = Point()
            p.x = world_pos[0]
            p.y = world_pos[1]
            p.z = 0.0
            marker.points.append(p)

        self.path_marker_pub.publish(marker)


def main(args=None):
    """Main function to run RRT node."""
    rclpy.init(args=args)

    node = RRTNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
