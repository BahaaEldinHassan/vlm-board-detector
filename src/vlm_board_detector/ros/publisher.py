from __future__ import annotations

import json
import time
from pathlib import Path


def publish_detection_json(input_path: str | Path, topic: str = "/vlm_board_detector/targets", once: bool = True) -> None:
    try:
        import rclpy
        from rclpy.node import Node
        from std_msgs.msg import String
    except ImportError as exc:
        raise RuntimeError(
            "ROS2 Python packages are not available. On Ubuntu 22.04, install and source ROS2 Humble first: "
            "source /opt/ros/humble/setup.bash"
        ) from exc

    payload = Path(input_path).read_text(encoding="utf-8")

    class DetectionPublisher(Node):
        def __init__(self) -> None:
            super().__init__("vlm_board_detector_publisher")
            self.publisher = self.create_publisher(String, topic, 10)

        def publish_payload(self) -> None:
            message = String()
            message.data = json.dumps(json.loads(payload))
            self.publisher.publish(message)
            self.get_logger().info(f"Published detection payload to {topic}")

    rclpy.init()
    node = DetectionPublisher()
    try:
        node.publish_payload()
        if once:
            rclpy.spin_once(node, timeout_sec=0.5)
        else:
            while rclpy.ok():
                node.publish_payload()
                time.sleep(1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
