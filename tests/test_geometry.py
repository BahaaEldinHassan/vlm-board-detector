from vlm_board_detector.coordinates.geometry import CameraIntrinsics, apply_transform, deproject_pixel_to_point, median_depth


def test_deproject_pixel_to_point_at_center():
    intrinsics = CameraIntrinsics(width=640, height=480, fx=600.0, fy=600.0, ppx=320.0, ppy=240.0)

    point = deproject_pixel_to_point([320, 240], 0.5, intrinsics)

    assert point == [0.0, 0.0, 0.5]


def test_median_depth_filters_invalid_values():
    depth = [[0.0, 0.1, 0.2], [3.0, 0.3, 0.4]]

    assert median_depth(depth, min_depth_m=0.05, max_depth_m=1.0) == 0.25


def test_apply_transform():
    matrix = [
        [1000.0, 0.0, 0.0, 10.0],
        [0.0, 1000.0, 0.0, 20.0],
        [0.0, 0.0, 1000.0, 30.0],
        [0.0, 0.0, 0.0, 1.0],
    ]

    assert apply_transform([0.1, 0.2, 0.3], matrix) == [110.0, 220.0, 330.0]
