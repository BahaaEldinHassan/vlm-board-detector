import json

from fine_tuning.scripts.convert_label_studio_export import main as convert_main
from fine_tuning.scripts.convert_label_studio_export import resolve_project_image_path
from fine_tuning.scripts.prepare_label_studio_tasks import annotation_to_label_studio_region


def test_annotation_to_label_studio_region():
    region = annotation_to_label_studio_region(
        {"label": "resistor", "bbox_norm_1000": [100, 200, 300, 500]},
        width=1280,
        height=720,
    )

    assert region["value"]["x"] == 10.0
    assert region["value"]["y"] == 20.0
    assert region["value"]["width"] == 20.0
    assert region["value"]["height"] == 30.0
    assert region["value"]["rectanglelabels"] == ["resistor"]


def test_convert_label_studio_export(tmp_path, monkeypatch):
    export = [
        {
            "data": {
                "image": "/data/local-files/?d=data/raw/captures/capture_1_color.jpg",
                "image_path": "data/raw/captures/capture_1_color.jpg",
            },
            "annotations": [
                {
                    "cancelled": False,
                    "result": [
                        {
                            "from_name": "label",
                            "to_name": "image",
                            "type": "rectanglelabels",
                            "value": {
                                "x": 10.0,
                                "y": 20.0,
                                "width": 30.0,
                                "height": 40.0,
                                "rectanglelabels": ["corner screw"],
                            },
                        }
                    ],
                }
            ],
        }
    ]
    export_path = tmp_path / "export.json"
    output_dir = tmp_path / "annotations"
    export_path.write_text(json.dumps(export), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "convert_label_studio_export.py",
            "--export",
            str(export_path),
            "--output-dir",
            str(output_dir),
        ],
    )

    convert_main()

    output = json.loads((output_dir / "capture_1_color.json").read_text(encoding="utf-8"))
    assert output["objects"] == [
        {"label": "corner screw", "bbox_norm_1000": [100.0, 200.0, 400.0, 600.0]}
    ]


def test_resolve_label_studio_upload_path_to_local_capture(tmp_path, monkeypatch):
    captures = tmp_path / "data" / "raw" / "captures"
    captures.mkdir(parents=True)
    (captures / "capture_1_color.jpg").write_text("x", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    resolved = resolve_project_image_path("/data/upload/1/abc12345-capture_1_color.jpg")

    assert resolved == "data/raw/captures/capture_1_color.jpg"
