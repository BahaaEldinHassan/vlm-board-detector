from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert simple annotation JSON files into Qwen grounding JSONL.")
    parser.add_argument("--annotations", default="data/annotations")
    parser.add_argument("--output", default="fine_tuning/datasets/train.jsonl")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for path in sorted(Path(args.annotations).glob("*.json")):
            annotation = json.loads(path.read_text(encoding="utf-8"))
            image = annotation["image"]
            objects = annotation.get("objects", [])
            example = {
                "image": image,
                "messages": [
                    {
                        "role": "user",
                        "content": "Locate the requested board parts. Return strict JSON with objects, labels, and bbox_norm_1000.",
                    },
                    {
                        "role": "assistant",
                        "content": json.dumps({"objects": objects}, separators=(",", ":")),
                    },
                ],
            }
            handle.write(json.dumps(example) + "\n")
            count += 1
    print(f"Wrote {count} examples to {output}")


if __name__ == "__main__":
    main()
