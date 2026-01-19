"""
A* Path Planning ROS2 Node

This node provides A* path planning as a ROS2 service.
It accepts start and goal positions, plans a path using A*,
and publishes the result along with visualization markers.
"""

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Path, OccupancyGrid
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA, Header
import numpy as np
from typing import Tuple, List

from astar_planner.astar_algorithm import AStarPlanner


class AStarNode(Node):
    """
    ROS2 Node for A* path planning.

    Subscribes to:
        - /map (nav_msgs/OccupancyGrid): Occupancy grid map
        - /goal_pose (geometry_msgs/PoseStamped): Goal position

    Publishes:
        - /planned_path (nav_msgs/Path): Computed path
        - /path_markers (visualization_msgs/MarkerArray): Path visualization
        - /explored_nodes (visualization_msgs/Marker): Explored nodes visualization
    """

    def __init__(self):
        super().__init__("astar_planner_node")

        # Parameters
        self.declare_parameter("allow_diagonal", True)
        self.declare_parameter("heuristic", "euclidean")
        self.declare_parameter("map_frame", "map")
        self.declare_parameter("resolution", 0.05)  # meters per cell

        # Get parameters
        allow_diagonal = self.get_parameter("allow_diagonal").value
        heuristic = self.get_parameter("heuristic").value
        self.map_frame = self.get_parameter("map_frame").value
        self.resolution = self.get_parameter("resolution").value

        # Initialize planner
        self.planner = AStarPlanner(allow_diagonal=allow_diagonal, heuristic=heuristic)

        # State
        self.map_data = None
        self.map_width = 0
        self.map_height = 0
        self.map_origin = (0.0, 0.0)
        self.current_pose = None

        # Subscribers
        self.map_sub = self.create_subscription(
            OccupancyGrid, "/map", self.map_callback, 10
        )

        self.goal_sub = self.create_subscription(
            PoseStamped, "/goal_pose", self.goal_callback, 10
        )

        self.pose_sub = self.create_subscription(
            PoseStamped, "/current_pose", self.pose_callback, 10
        )

        # Publishers
        self.path_pub = self.create_publisher(Path, "/planned_path", 10)
        self.markers_pub = self.create_publisher(MarkerArray, "/path_markers", 10)
        self.explored_pub = self.create_publisher(Marker, "/explored_nodes", 10)

        self.get_logger().info("A* Planner Node initialized")
        self.get_logger().info(f"  Diagonal movement: {allow_diagonal}")
        self.get_logger().info(f"  Heuristic: {heuristic}")

    def map_callback(self, msg: OccupancyGrid):
        """Process incoming occupancy grid map."""
        self.map_width = msg.info.width
        self.map_height = msg.info.height
        self.resolution = msg.info.resolution
        self.map_origin = (msg.info.origin.position.x, msg.info.origin.position.y)

        # Convert map data to numpy array
        map_array = np.array(msg.data, dtype=np.int8).reshape(
            (self.map_height, self.map_width)
        )

        # Convert to binary occupancy (0=free, 1=occupied)
        # ROS convention: -1=unknown, 0=free, 100=occupied
        self.map_data = np.where(map_array > 50, 1, 0).astype(np.int8)

        self.planner.set_grid(self.map_data)

        self.get_logger().info(f"Map received: {self.map_width}x{self.map_height}")

    def pose_callback(self, msg: PoseStamped):
        """Update current pose."""
        self.current_pose = msg

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        """
        Convert world coordinates to grid coordinates.

        Args:
            x, y: World coordinates in meters

        Returns:
            Grid coordinates (grid_x, grid_y)
        """
        grid_x = int((x - self.map_origin[0]) / self.resolution)
        grid_y = int((y - self.map_origin[1]) / self.resolution)
        return grid_x, grid_y

    def grid_to_world(self, grid_x: int, grid_y: int) -> Tuple[float, float]:
        """
        Convert grid coordinates to world coordinates.

        Args:
            grid_x, grid_y: Grid coordinates

        Returns:
            World coordinates (x, y) in meters
        """
        x = grid_x * self.resolution + self.map_origin[0]
        y = grid_y * self.resolution + self.map_origin[1]
        return x, y

    def goal_callback(self, msg: PoseStamped):
        """Process goal and plan path."""
        if self.map_data is None:
            self.get_logger().warn("No map available yet")
            return

        if self.current_pose is None:
            self.get_logger().warn("No current pose available")
            return

        # Convert poses to grid coordinates
        start_x = self.current_pose.pose.position.x
        start_y = self.current_pose.pose.position.y
        goal_x = msg.pose.position.x
        goal_y = msg.pose.position.y

        start_grid = self.world_to_grid(start_x, start_y)
        goal_grid = self.world_to_grid(goal_x, goal_y)

        self.get_logger().info(f"Planning path from {start_grid} to {goal_grid}")

        try:
            # Plan path
            path = self.planner.plan(start_grid, goal_grid)

            if path:
                stats = self.planner.get_statistics()
                self.get_logger().info(f"✓ Path found!")
                self.get_logger().info(f'  Waypoints: {stats["path_length"]}')
                self.get_logger().info(f'  Cost: {stats["path_cost"]:.2f}')
                self.get_logger().info(f'  Time: {stats["computation_time"]:.4f}s')
                self.get_logger().info(f'  Nodes explored: {stats["nodes_explored"]}')

                # Publish path
                self.publish_path(path)
                self.publish_markers(path)
            else:
                self.get_logger().warn("✗ No path found")

        except Exception as e:
            self.get_logger().error(f"Planning failed: {str(e)}")

    def publish_path(self, path: List[Tuple[int, int]]):
        """Publish planned path as nav_msgs/Path."""
        path_msg = Path()
        path_msg.header = Header()
        path_msg.header.stamp = self.get_clock().now().to_msg()
        path_msg.header.frame_id = self.map_frame

        for grid_x, grid_y in path:
            pose = PoseStamped()
            pose.header = path_msg.header

            # Convert to world coordinates
            world_x, world_y = self.grid_to_world(grid_x, grid_y)
            pose.pose.position.x = world_x
            pose.pose.position.y = world_y
            pose.pose.position.z = 0.0
            pose.pose.orientation.w = 1.0

            path_msg.poses.append(pose)

        self.path_pub.publish(path_msg)

    def publish_markers(self, path: List[Tuple[int, int]]):
        """Publish visualization markers for the path."""
        marker_array = MarkerArray()

        # Path line strip
        line_marker = Marker()
        line_marker.header = Header()
        line_marker.header.stamp = self.get_clock().now().to_msg()
        line_marker.header.frame_id = self.map_frame
        line_marker.ns = "path"
        line_marker.id = 0
        line_marker.type = Marker.LINE_STRIP
        line_marker.action = Marker.ADD
        line_marker.scale.x = 0.05  # Line width
        line_marker.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)  # Green

        for grid_x, grid_y in path:
            point = Point()
            world_x, world_y = self.grid_to_world(grid_x, grid_y)
            point.x = world_x
            point.y = world_y
            point.z = 0.1
            line_marker.points.append(point)

        marker_array.markers.append(line_marker)

        # Waypoint spheres
        for i, (grid_x, grid_y) in enumerate(path[::5]):  # Every 5th waypoint
            sphere_marker = Marker()
            sphere_marker.header = line_marker.header
            sphere_marker.ns = "waypoints"
            sphere_marker.id = i + 1
            sphere_marker.type = Marker.SPHERE
            sphere_marker.action = Marker.ADD

            world_x, world_y = self.grid_to_world(grid_x, grid_y)
            sphere_marker.pose.position.x = world_x
            sphere_marker.pose.position.y = world_y
            sphere_marker.pose.position.z = 0.1
            sphere_marker.pose.orientation.w = 1.0

            sphere_marker.scale.x = 0.1
            sphere_marker.scale.y = 0.1
            sphere_marker.scale.z = 0.1
            sphere_marker.color = ColorRGBA(r=0.0, g=0.0, b=1.0, a=0.8)  # Blue

            marker_array.markers.append(sphere_marker)

        self.markers_pub.publish(marker_array)


def main(args=None):
    rclpy.init(args=args)
    node = AStarNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
