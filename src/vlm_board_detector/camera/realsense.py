from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vlm_board_detector.coordinates import CameraIntrinsics


@dataclass(slots=True)
class FrameBundle:
    frame_id: str
    timestamp: str
    color: Any
    depth: Any
    intrinsics: CameraIntrinsics


class RealSenseCamera:
    def __init__(
        self,
        color_width: int = 1280,
        color_height: int = 720,
        color_fps: int = 30,
        depth_width: int = 1280,
        depth_height: int = 720,
        depth_fps: int = 30,
        align_depth_to_color: bool = True,
    ):
        self.color_width = color_width
        self.color_height = color_height
        self.color_fps = color_fps
        self.depth_width = depth_width
        self.depth_height = depth_height
        self.depth_fps = depth_fps
        self.align_depth_to_color = align_depth_to_color
        self._rs = None
        self._np = None
        self._pipeline = None
        self._align = None
        self._depth_scale = None

    def start(self) -> None:
        import numpy as np
        import pyrealsense2 as rs

        self._rs = rs
        self._np = np
        config = rs.config()
        config.enable_stream(rs.stream.color, self.color_width, self.color_height, rs.format.bgr8, self.color_fps)
        config.enable_stream(rs.stream.depth, self.depth_width, self.depth_height, rs.format.z16, self.depth_fps)
        self._pipeline = rs.pipeline()
        profile = self._pipeline.start(config)
        self._depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self._align = rs.align(rs.stream.color) if self.align_depth_to_color else None

    def read(self) -> FrameBundle:
        if self._pipeline is None or self._rs is None or self._np is None:
            raise RuntimeError("RealSenseCamera.start() must be called before read().")

        frames = self._pipeline.wait_for_frames()
        if self._align is not None:
            frames = self._align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()
        if not color_frame or not depth_frame:
            raise RuntimeError("Could not read RealSense color/depth frames.")

        color = self._np.asanyarray(color_frame.get_data())
        depth_raw = self._np.asanyarray(depth_frame.get_data())
        if self._depth_scale is None:
            raise RuntimeError("RealSense depth scale is not available.")
        depth_m = depth_raw.astype("float32") * float(self._depth_scale)
        video_profile = color_frame.profile.as_video_stream_profile()
        intr = video_profile.intrinsics
        intrinsics = CameraIntrinsics(
            width=int(intr.width),
            height=int(intr.height),
            fx=float(intr.fx),
            fy=float(intr.fy),
            ppx=float(intr.ppx),
            ppy=float(intr.ppy),
        )
        timestamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        frame_id = f"capture_{int(time.time() * 1000)}"
        return FrameBundle(frame_id=frame_id, timestamp=timestamp, color=color, depth=depth_m, intrinsics=intrinsics)

    def stop(self) -> None:
        if self._pipeline is not None:
            self._pipeline.stop()
            self._pipeline = None


def save_frame_bundle(
    bundle: FrameBundle,
    directory: str | Path,
    include_depth: bool = False,
) -> dict[str, str]:
    import cv2

    output_dir = Path(directory)
    output_dir.mkdir(parents=True, exist_ok=True)
    color_path = output_dir / f"{bundle.frame_id}_color.jpg"
    cv2.imwrite(str(color_path), bundle.color)

    saved = {"color": str(color_path)}
    if not include_depth:
        return saved

    import numpy as np

    depth_path = output_dir / f"{bundle.frame_id}_depth.npy"
    metadata_path = output_dir / f"{bundle.frame_id}_metadata.json"
    np.save(depth_path, bundle.depth)
    metadata = {
        "frame_id": bundle.frame_id,
        "timestamp": bundle.timestamp,
        "color_path": str(color_path),
        "depth_path": str(depth_path),
        "intrinsics": asdict(bundle.intrinsics),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    saved["depth"] = str(depth_path)
    saved["metadata"] = str(metadata_path)
    return saved


def load_frame_bundle(metadata_path: str | Path) -> FrameBundle:
    import cv2
    import numpy as np

    path = Path(metadata_path)
    metadata = json.loads(path.read_text(encoding="utf-8"))
    color = cv2.imread(metadata["color_path"])
    if color is None:
        raise FileNotFoundError(metadata["color_path"])
    depth = np.load(metadata["depth_path"])
    intrinsics = CameraIntrinsics(**metadata["intrinsics"])
    return FrameBundle(
        frame_id=metadata["frame_id"],
        timestamp=metadata["timestamp"],
        color=color,
        depth=depth,
        intrinsics=intrinsics,
    )
