"""
RRT* Path Planning ROS2 Node.

This node provides RRT* path planning as a ROS2 service, including:
- RRT* path planning with tree optimization
- Path and tree visualization
- Performance statistics publishing
"""

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import Header, ColorRGBA
import numpy as np
from typing import Optional, Tuple, List

from .rrt_star_algorithm import RRTStarPlanner


class RRTStarNode(Node):
    """ROS2 node for RRT* path planning."""

    def __init__(self):
        super().__init__("rrt_star_planner")

        # Declare parameters
        self.declare_parameter("step_size", 10.0)
        self.declare_parameter("max_iterations", 5000)
        self.declare_parameter("goal_sample_rate", 0.1)
        self.declare_parameter("goal_tolerance", 5.0)
        self.declare_parameter("search_radius", 30.0)
        self.declare_parameter("seed", -1)

        # Get parameters
        step_size = self.get_parameter("step_size").value
        max_iterations = self.get_parameter("max_iterations").value
        goal_sample_rate = self.get_parameter("goal_sample_rate").value
        goal_tolerance = self.get_parameter("goal_tolerance").value
        search_radius = self.get_parameter("search_radius").value
        seed = self.get_parameter("seed").value

        # Initialize planner
        if seed == -1:
            seed = None
        self.planner = RRTStarPlanner(
            step_size=step_size,
            max_iterations=max_iterations,
            goal_sample_rate=goal_sample_rate,
            goal_tolerance=goal_tolerance,
            search_radius=search_radius,
            seed=seed,
        )

        # Subscribers
        self.map_sub = self.create_subscription(
            OccupancyGrid, "map", self.map_callback, 10
        )

        self.goal_sub = self.create_subscription(
            PoseStamped, "goal_pose", self.goal_callback, 10
        )

        # Publishers
        self.path_pub = self.create_publisher(Path, "rrt_star_path", 10)
        self.tree_pub = self.create_publisher(MarkerArray, "rrt_star_tree", 10)
        self.stats_pub = self.create_publisher(Marker, "rrt_star_stats", 10)

        # State
        self.current_map: Optional[np.ndarray] = None
        self.map_resolution: float = 0.05
        self.map_origin: Tuple[float, float] = (0.0, 0.0)
        self.start_pose: Optional[Tuple[int, int]] = None

        self.get_logger().info(f"RRT* planner node started")
        self.get_logger().info(f"  step_size: {step_size}")
        self.get_logger().info(f"  max_iterations: {max_iterations}")
        self.get_logger().info(f"  goal_sample_rate: {goal_sample_rate}")
        self.get_logger().info(f"  goal_tolerance: {goal_tolerance}")
        self.get_logger().info(f"  search_radius: {search_radius}")

    def map_callback(self, msg: OccupancyGrid):
        """Process incoming map data."""
        width = msg.info.width
        height = msg.info.height

        # Convert to numpy array
        data = np.array(msg.data).reshape((height, width))

        # Convert to binary (occupied/free)
        self.current_map = (data > 50).astype(int)

        self.map_resolution = msg.info.resolution
        self.map_origin = (msg.info.origin.position.x, msg.info.origin.position.y)

        # Set start to map center for now
        self.start_pose = (height // 2, width // 2)

        self.get_logger().info(f"Received map: {width}x{height}")

    def goal_callback(self, msg: PoseStamped):
        """Process goal pose and plan path."""
        if self.current_map is None:
            self.get_logger().warn("No map received yet")
            return

        # Convert goal from world to grid coordinates
        goal_x = int((msg.pose.position.x - self.map_origin[0]) / self.map_resolution)
        goal_y = int((msg.pose.position.y - self.map_origin[1]) / self.map_resolution)
        goal = (goal_y, goal_x)

        self.get_logger().info(f"Planning path from {self.start_pose} to {goal}")

        # Plan path
        path = self.planner.plan(self.current_map, self.start_pose, goal)

        if path:
            stats = self.planner.get_statistics()
            self.get_logger().info(
                f"Path found! Length: {len(path)}, "
                f'Nodes: {stats["nodes_explored"]}, '
                f'Rewires: {stats["rewire_count"]}, '
                f'Time: {stats["planning_time"]:.3f}s'
            )

            # Publish path
            self.publish_path(path, msg.header.frame_id)

            # Publish tree visualization
            self.publish_tree(msg.header.frame_id)

            # Publish statistics
            self.publish_statistics(stats, msg.header.frame_id)
        else:
            self.get_logger().warn("No path found")

    def publish_path(self, path: List[Tuple[int, int]], frame_id: str):
        """Publish planned path."""
        path_msg = Path()
        path_msg.header = Header()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = frame_id

        for y, x in path:
            pose = PoseStamped()
            pose.header = path_msg.header

            # Convert grid to world coordinates
            pose.pose.position.x = x * self.map_resolution + self.map_origin[0]
            pose.pose.position.y = y * self.map_resolution + self.map_origin[1]
            pose.pose.position.z = 0.0

            pose.pose.orientation.w = 1.0

            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)

    def publish_tree(self, frame_id: str):
        """Publish RRT* tree for visualization."""
        marker_array = MarkerArray()

        # Create line list marker for tree edges
        marker = Marker()
        marker.header = Header()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = frame_id
        marker.ns = "rrt_star_tree"
        marker.id = 0
        marker.type = Marker.LINE_LIST
        marker.action = Marker.ADD
        marker.scale.x = 0.02  # Line width
        marker.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=0.6)

        # Add all tree edges
        for node in self.planner.nodes:
            if node.parent is not None:
                # Start point (child)
                p1 = Point()
                p1.x = node.position[1] * self.map_resolution + self.map_origin[0]
                p1.y = node.position[0] * self.map_resolution + self.map_origin[1]
                p1.z = 0.0

                # End point (parent)
                p2 = Point()
                p2.x = (
                    node.parent.position[1] * self.map_resolution + self.map_origin[0]
                )
                p2.y = (
                    node.parent.position[0] * self.map_resolution + self.map_origin[1]
                )
                p2.z = 0.0

                marker.points.append(p1)
                marker.points.append(p2)

        marker_array.markers.append(marker)
        self.tree_pub.publish(marker_array)

    def publish_statistics(self, stats: dict, frame_id: str):
        """Publish planning statistics as text marker."""
        marker = Marker()
        marker.header = Header()
        marker.header.stamp = self.get_clock().now().to_msg()
        marker.header.frame_id = frame_id
        marker.ns = "rrt_star_stats"
        marker.id = 0
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD

        # Position text in upper left corner
        marker.pose.position.x = self.map_origin[0]
        marker.pose.position.y = (
            self.map_origin[1] + self.current_map.shape[0] * self.map_resolution
        )
        marker.pose.position.z = 1.0

        marker.scale.z = 0.5  # Text size
        marker.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)

        marker.text = (
            f"RRT* Statistics\n"
            f"Nodes: {stats['nodes_explored']}\n"
            f"Tree Size: {stats['tree_size']}\n"
            f"Rewires: {stats['rewire_count']}\n"
            f"Time: {stats['planning_time']:.3f}s"
        )

        self.stats_pub.publish(marker)


def main(args=None):
    """Main entry point."""
    rclpy.init(args=args)
    node = RRTStarNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
