from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Xet can be fast, but on some Windows/network combinations it can stall on
# large model shards with range-request errors. Let users override this env var
# explicitly, but prefer the more boring Hub download path for local smoke tests.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def main() -> int:
    parser = argparse.ArgumentParser(description="Load Qwen3-VL in 4-bit and run one tiny inference.")
    parser.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--dataset", default="fine_tuning/datasets/train.jsonl")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to torch.")

    print("Model:", args.model)
    print("HF cache:", os.environ.get("HF_HOME") or str(Path.home() / ".cache" / "huggingface"))
    print("Downloading/checking model snapshot. This is the slow part the first time.")
    snapshot_path = snapshot_download(
        args.model,
        local_files_only=args.local_files_only,
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx"],
    )
    print("Snapshot path:", snapshot_path)
    if args.download_only:
        print("Download-only complete.")
        return 0

    row = first_row(Path(args.dataset))
    image_path = Path(row["image"])
    image = Image.open(image_path).convert("RGB")
    image.thumbnail((args.image_size, args.image_size))
    prompt = row["conversations"][0]["value"].replace("<image>\n", "").replace("<image>", "").strip()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("Loading processor.")
    processor = AutoProcessor.from_pretrained(snapshot_path, trust_remote_code=True)
    print("Loading model in 4-bit. This can still take several minutes on Windows.")
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot_path,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.eval()
    print_memory("after load")

    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

    print("Running generate...")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    decoded = processor.batch_decode(output, skip_special_tokens=True)[0]
    print_memory("after generate")
    print(decoded)
    return 0


def first_row(path: Path) -> dict:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            return json.loads(line)
    raise ValueError(f"No rows found in {path}")


def print_memory(label: str) -> None:
    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(
        f"CUDA memory {label}: free={free / 1024**3:.2f}GB "
        f"total={total / 1024**3:.2f}GB allocated={allocated / 1024**3:.2f}GB "
        f"reserved={reserved / 1024**3:.2f}GB"
    )


if __name__ == "__main__":
    raise SystemExit(main())
