"""
Launch file for the Skidpad ICP node (ASURT topic contract).

Usage
-----
  ros2 launch skidpad_icp skidpad_launch.py
  ros2 launch skidpad_icp skidpad_launch.py input_source:=map
  ros2 launch skidpad_icp skidpad_launch.py lookahead_distance:=25.0 publish_rate:=20.0
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("input_source", default_value="auto",
                              description="Cone input source: auto | map | perception"),
        DeclareLaunchArgument("global_cones_topic", default_value="/map/global_cones",
                              description="Global LandmarkArray cone topic"),
        DeclareLaunchArgument("perception_topic", default_value="/perception_landmarks",
                              description="Local base_link LandmarkArray cone topic"),
        DeclareLaunchArgument("odometry_topic", default_value="/odom",
                              description="Vehicle Odometry topic"),
        DeclareLaunchArgument("path_topic", default_value="/planning/skidpad/path",
                              description="Output nav_msgs/Path topic"),
        DeclareLaunchArgument("shared_path_topic", default_value="",
                              description="Optional shared nav_msgs/Path topic (e.g. /planning/path)"),
        DeclareLaunchArgument("markers_topic", default_value="/planning/skidpad/markers",
                              description="Output visualization_msgs/MarkerArray topic"),
        DeclareLaunchArgument("status_topic", default_value="/planning/skidpad/status",
                              description="Output JSON status topic"),
        DeclareLaunchArgument("min_cones", default_value="14",
                              description="Minimum cones before running ICP registration"),
        DeclareLaunchArgument("validation_count", default_value="3",
                              description="Consecutive valid ICP passes required to lock & track"),
        DeclareLaunchArgument("lookahead_distance", default_value="25.0",
                              description="Metres of path published ahead of the vehicle"),
        DeclareLaunchArgument("publish_rate", default_value="40.0",
                              description="Node update rate (Hz)"),
        DeclareLaunchArgument("publish_stride", default_value="5",
                              description="Publish every Nth 0.1m waypoint (5 = 0.5m spacing)"),
        DeclareLaunchArgument("marker_rate_hz", default_value="10.0",
                              description="RViz marker publish rate (Hz)"),
        DeclareLaunchArgument("publish_on_odom", default_value="true",
                              description="Trigger immediate path slicing on new /odom during TRACKING"),
        DeclareLaunchArgument("publish_without_cones", default_value="true",
                              description="Publish initial entry path while waiting for ICP validation"),
        DeclareLaunchArgument("layout", default_value="fs27",
                              description="Skidpad layout preset: fs27 (Simulation-27) | eufs"),
        DeclareLaunchArgument("frame_id", default_value="map",
                              description="Global coordinate frame ID"),
        DeclareLaunchArgument("use_sim_time", default_value="true",
                              description="Use /clock simulation time"),

        Node(
            package="skidpad_icp",
            executable="skidpad_node",
            name="asurt_skidpad_planner",
            output="screen",
            parameters=[{
                "use_sim_time": LaunchConfiguration("use_sim_time"),
                "layout": LaunchConfiguration("layout"),
                "input_source": LaunchConfiguration("input_source"),
                "global_cones_topic": LaunchConfiguration("global_cones_topic"),
                "perception_topic": LaunchConfiguration("perception_topic"),
                "odometry_topic": LaunchConfiguration("odometry_topic"),
                "path_topic": LaunchConfiguration("path_topic"),
                "shared_path_topic": LaunchConfiguration("shared_path_topic"),
                "markers_topic": LaunchConfiguration("markers_topic"),
                "status_topic": LaunchConfiguration("status_topic"),
                "min_cones": LaunchConfiguration("min_cones"),
                "validation_count": LaunchConfiguration("validation_count"),
                "lookahead_distance": LaunchConfiguration("lookahead_distance"),
                "publish_rate": LaunchConfiguration("publish_rate"),
                "publish_stride": LaunchConfiguration("publish_stride"),
                "marker_rate_hz": LaunchConfiguration("marker_rate_hz"),
                "publish_on_odom": LaunchConfiguration("publish_on_odom"),
                "publish_without_cones": LaunchConfiguration("publish_without_cones"),
                "frame_id": LaunchConfiguration("frame_id"),
            }],
        ),
    ])
