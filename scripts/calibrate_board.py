from __future__ import annotations

from pathlib import Path


def main() -> None:
    print(
        "Calibration v1 is config-driven. Measure camera-to-board and camera-to-robot transforms, "
        "then edit configs/calibration/board_transform.yaml and robot_transform.yaml."
    )
    print(f"Board transform: {Path('configs/calibration/board_transform.yaml').resolve()}")
    print(f"Robot transform: {Path('configs/calibration/robot_transform.yaml').resolve()}")


if __name__ == "__main__":
    main()
