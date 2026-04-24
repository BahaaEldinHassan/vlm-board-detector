from __future__ import annotations

import argparse
import time
from pathlib import Path

from vlm_board_detector.camera.realsense import RealSenseCamera, save_frame_bundle


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/raw/captures")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args()

    camera = RealSenseCamera()
    camera.start()
    try:
        for index in range(args.count):
            bundle = camera.read()
            saved = save_frame_bundle(bundle, Path(args.output))
            print(f"{index + 1}/{args.count}: {saved['metadata']}")
            time.sleep(args.interval)
    finally:
        camera.stop()


if __name__ == "__main__":
    main()
