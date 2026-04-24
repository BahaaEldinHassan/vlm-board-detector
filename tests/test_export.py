import json

from vlm_board_detector.export.writers import write_csv, write_json, write_jsonl


def test_export_writers(tmp_path):
    record = {
        "timestamp": "2026-04-24T10:15:00Z",
        "frame_id": "capture_1",
        "model": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "objects": [
            {
                "label": "knob",
                "bbox_px": [1, 2, 3, 4],
                "target_px": [2, 3],
                "camera_xyz_m": [0.1, 0.2, 0.3],
                "source": "qwen3vl-8b-gguf",
            }
        ],
    }

    json_path = write_json(record, tmp_path / "latest.json")
    jsonl_path = write_jsonl(record, tmp_path / "detections.jsonl", append=False)
    csv_path = write_csv(record, tmp_path / "detections.csv", append=False)

    assert json.loads(json_path.read_text())["objects"][0]["label"] == "knob"
    assert len(jsonl_path.read_text().splitlines()) == 1
    assert "knob" in csv_path.read_text()
