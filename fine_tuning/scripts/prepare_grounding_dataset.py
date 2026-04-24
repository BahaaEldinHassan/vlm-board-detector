from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_PROMPT = (
    "<image>\n"
    "Locate the requested board parts. Return strict JSON with objects, labels, and bbox_norm_1000."
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert board annotation JSON files into Qwen-VL fine-tuning JSONL."
    )
    parser.add_argument("--annotations", default="data/annotations")
    parser.add_argument("--output", default="fine_tuning/datasets/train.jsonl")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for path in sorted(Path(args.annotations).glob("*.json")):
            annotation = json.loads(path.read_text(encoding="utf-8"))
            image = annotation["image"]
            objects = clean_objects(annotation.get("objects", []))
            example = {
                "image": image,
                "conversations": [
                    {
                        "from": "human",
                        "value": args.prompt,
                    },
                    {
                        "from": "gpt",
                        "value": json.dumps({"objects": objects}, separators=(",", ":")),
                    },
                ],
            }
            handle.write(json.dumps(example) + "\n")
            count += 1
    print(f"Wrote {count} examples to {output}")


def clean_objects(objects: list[dict]) -> list[dict]:
    cleaned = []
    for obj in objects:
        label = str(obj.get("label", "")).strip()
        bbox = obj.get("bbox_norm_1000")
        if not label or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        cleaned.append(
            {
                "label": label,
                "bbox_norm_1000": [round(float(value), 2) for value in bbox],
            }
        )
    return cleaned


if __name__ == "__main__":
    main()
