"""
Launch file for the Skidpad ICP node.

Usage
-----
  ros2 launch skidpad_icp skidpad_launch.py
  ros2 launch skidpad_icp skidpad_launch.py use_ground_truth:=true
  ros2 launch skidpad_icp skidpad_launch.py lookahead_distance:=30.0 publish_rate:=30.0
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # ---- Arguments (overridable from CLI) ----
        DeclareLaunchArgument("use_ground_truth", default_value="false",
                              description="Use /ground_truth/cones instead of /slam/cones"),
        DeclareLaunchArgument("cones_topic", default_value="",
                              description="Override cone topic name (empty = auto)"),
        DeclareLaunchArgument("odom_topic", default_value="/odometry/filtered",
                              description="Odometry topic name"),
        DeclareLaunchArgument("path_topic", default_value="/skidpad/path",
                              description="Output Path topic for controller"),
        DeclareLaunchArgument("cones_in_vehicle_frame", default_value="auto",
                              description="Transform cones from base_link/base_footprint to map ('auto', 'true', 'false')"),
        DeclareLaunchArgument("min_cones", default_value="8",
                              description="Minimum cones before attempting ICP registration"),
        DeclareLaunchArgument("validation_count", default_value="3",
                              description="Consecutive successful ICP passes to accept"),
        DeclareLaunchArgument("lookahead_distance", default_value="25.0",
                              description="Metres of path published ahead of the vehicle"),
        DeclareLaunchArgument("publish_rate", default_value="20.0",
                              description="Pipeline tick rate (Hz)"),
        DeclareLaunchArgument("frame_id", default_value="map",
                              description="Frame ID for the published Path"),

        # ---- Node ----
        Node(
            package="skidpad_icp",
            executable="skidpad_node",
            name="skidpad_node",
            output="screen",
            parameters=[{
                "use_ground_truth": LaunchConfiguration("use_ground_truth"),
                "cones_topic": LaunchConfiguration("cones_topic"),
                "odom_topic": LaunchConfiguration("odom_topic"),
                "path_topic": LaunchConfiguration("path_topic"),
                "cones_in_vehicle_frame": LaunchConfiguration("cones_in_vehicle_frame"),
                "min_cones": LaunchConfiguration("min_cones"),
                "validation_count": LaunchConfiguration("validation_count"),
                "lookahead_distance": LaunchConfiguration("lookahead_distance"),
                "publish_rate": LaunchConfiguration("publish_rate"),
                "frame_id": LaunchConfiguration("frame_id"),
            }],
            # Remap topics if your sim uses different names:
            # remappings=[
            #     ("/odometry/filtered", "/ground_truth/odom"),
            # ],
        ),
    ])
