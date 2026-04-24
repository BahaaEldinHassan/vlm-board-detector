from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import yaml
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


@dataclass
class GroundingExample:
    image: Path
    prompt: str
    answer: str


class GroundingDataset(Dataset[GroundingExample]):
    def __init__(self, path: Path) -> None:
        self.examples: list[GroundingExample] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            conversations = row["conversations"]
            prompt = conversations[0]["value"].replace("<image>\n", "").replace("<image>", "").strip()
            answer = conversations[1]["value"].strip()
            self.examples.append(GroundingExample(Path(row["image"]), prompt, answer))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> GroundingExample:
        return self.examples[index]


class QwenGroundingCollator:
    def __init__(self, processor: Any) -> None:
        self.processor = processor

    def __call__(self, examples: list[GroundingExample]) -> dict[str, torch.Tensor]:
        if len(examples) != 1:
            raise ValueError("This local trainer intentionally supports batch_size=1 for VRAM control.")

        example = examples[0]
        image = Image.open(example.image).convert("RGB")
        user_messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": example.prompt}],
            }
        ]
        full_messages = user_messages + [
            {"role": "assistant", "content": [{"type": "text", "text": example.answer}]}
        ]
        prompt_text = self.processor.apply_chat_template(
            user_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = self.processor.apply_chat_template(
            full_messages,
            tokenize=False,
            add_generation_prompt=False,
        )

        inputs = self.processor(text=[full_text], images=[image], return_tensors="pt")
        prompt_inputs = self.processor(text=[prompt_text], images=[image], return_tensors="pt")

        labels = inputs["input_ids"].clone()
        prompt_len = min(prompt_inputs["input_ids"].shape[1], labels.shape[1])
        labels[:, :prompt_len] = -100
        if getattr(self.processor, "tokenizer", None) is not None:
            pad_token_id = self.processor.tokenizer.pad_token_id
            if pad_token_id is not None:
                labels[labels == pad_token_id] = -100
        inputs["labels"] = labels
        return inputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Tiny Qwen3-VL LoRA/QLoRA trainer for board grounding.")
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-micro-steps", type=int, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()

    recipe = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8"))
    model_id = recipe["base_model"]
    output_dir = Path(recipe["output_dir"])
    train_cfg = recipe.get("train", {})
    lora_cfg = recipe.get("lora", {})
    quant_cfg = recipe.get("quantization", {})

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to torch.")

    processor_kwargs: dict[str, Any] = {}
    image_max_pixels = recipe.get("image_max_pixels")
    if image_max_pixels is not None:
        processor_kwargs["max_pixels"] = int(image_max_pixels)

    print(f"Model: {model_id}", flush=True)
    print(
        f"Image max pixels: {image_max_pixels if image_max_pixels is not None else 'processor default'}",
        flush=True,
    )
    print(f"Output: {output_dir}", flush=True)
    print_memory("before load")

    processor = AutoProcessor.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
        **processor_kwargs,
    )

    if args.download_only:
        snapshot_path = snapshot_download(
            model_id,
            local_files_only=args.local_files_only,
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx"],
        )
        print(f"Download-only complete: {snapshot_path}", flush=True)
        return 0

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=bool(quant_cfg.get("load_in_4bit", True)),
        bnb_4bit_quant_type=quant_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        trust_remote_code=True,
        local_files_only=args.local_files_only,
    )
    model.config.use_cache = False

    if train_cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    peft_config = LoraConfig(
        r=int(lora_cfg.get("r", 8)),
        lora_alpha=int(lora_cfg.get("alpha", 16)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    print_memory("after lora load")

    train_dataset = GroundingDataset(Path(recipe["train_dataset"]))
    collator = QwenGroundingCollator(processor)
    batch_size = int(train_cfg.get("batch_size", 1))
    if batch_size != 1:
        raise ValueError("Use batch_size: 1 for local 12 GB VRAM QLoRA.")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collator)

    grad_accum = int(train_cfg.get("gradient_accumulation_steps", 1))
    epochs = int(train_cfg.get("epochs", 1))
    max_steps = args.max_steps
    max_micro_steps = args.max_micro_steps
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=float(train_cfg.get("learning_rate", 5e-5)),
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    micro_step = 0
    for epoch in range(epochs):
        for batch in train_loader:
            print(f"micro_step={micro_step + 1} epoch={epoch + 1} forward/backward start", flush=True)
            batch = move_to_device(batch, model.device)
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()
            micro_step += 1
            print(
                f"micro_step={micro_step} epoch={epoch + 1} "
                f"loss={loss.item() * grad_accum:.4f}",
                flush=True,
            )
            print_memory(f"after micro_step {micro_step}")
            if max_micro_steps is not None and micro_step >= max_micro_steps:
                save_adapter(model, processor, output_dir)
                return 0

            should_step = micro_step % grad_accum == 0
            if should_step:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                print(f"step={global_step} epoch={epoch + 1} loss={loss.item() * grad_accum:.4f}", flush=True)
                print_memory(f"after step {global_step}")
                if max_steps is not None and global_step >= max_steps:
                    save_adapter(model, processor, output_dir)
                    return 0

        if micro_step % grad_accum != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            print(f"step={global_step} epoch={epoch + 1} loss={loss.item() * grad_accum:.4f}", flush=True)
            print_memory(f"after step {global_step}")
            if max_steps is not None and global_step >= max_steps:
                save_adapter(model, processor, output_dir)
                return 0

    save_adapter(model, processor, output_dir)
    return 0


def move_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if hasattr(value, "to") else value for key, value in batch.items()}


def print_memory(label: str) -> None:
    free, total = torch.cuda.mem_get_info()
    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()
    print(
        f"CUDA memory {label}: "
        f"free={free / 1024**3:.2f}GB total={total / 1024**3:.2f}GB "
        f"allocated={allocated / 1024**3:.2f}GB reserved={reserved / 1024**3:.2f}GB",
        flush=True,
    )


def save_adapter(model: Any, processor: Any, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Saved LoRA adapter to {output_dir}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
