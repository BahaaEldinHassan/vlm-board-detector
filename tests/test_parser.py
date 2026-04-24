from vlm_board_detector.detection.parser import parse_detection_response, scale_detection
from vlm_board_detector.detection.parser import DetectionSet


def test_parse_fenced_qwen_json_and_scale_box():
    response = """```json
    {"objects":[{"label":"left knob","bbox_norm_1000":[200,300,400,500],"confidence":0.8}]}
    ```"""

    detections = parse_detection_response(response)

    assert len(detections) == 1
    assert detections[0].label == "left knob"
    scaled = scale_detection(detections[0], width=1280, height=720)
    assert scaled.bbox_px == [256, 216, 512, 360]
    assert scaled.target_px == [384, 288]


def test_parse_accepts_list_payload():
    detections = parse_detection_response('[{"label":"resistor","bbox":[0,0,1000,1000]}]')

    assert len(detections) == 1
    assert detections[0].bbox_norm_1000 == [0.0, 0.0, 1000.0, 1000.0]


def test_detection_set_includes_image_path():
    record = DetectionSet(
        frame_id="frame",
        image_path="data/raw/images/frame.jpg",
        image_size={"width": 10, "height": 10},
        model="model",
        timestamp="now",
    ).as_record()

    assert record["image_path"] == "data/raw/images/frame.jpg"
