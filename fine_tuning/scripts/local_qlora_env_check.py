from __future__ import annotations

import importlib.util
import sys


def main() -> int:
    print("Python:", sys.version)
    required = ["torch", "transformers", "peft", "datasets", "accelerate", "qwen_vl_utils"]
    optional = ["bitsandbytes"]
    missing = []
    for name in required + optional:
        available = importlib.util.find_spec(name) is not None
        print(f"{name}: {'ok' if available else 'missing'}")
        if name in required and not available:
            missing.append(name)

    if missing:
        print("\nMissing required packages. Install with:")
        print("uv sync --extra fine-tuning --extra dev")
        return 1

    import torch

    print("torch:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("cuda device:", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print(f"cuda memory free/total GB: {free / 1024**3:.2f}/{total / 1024**3:.2f}")
    else:
        print("CUDA is not visible to torch. QLoRA will not work locally until this is fixed.")
        return 2

    try:
        from transformers import BitsAndBytesConfig

        _ = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        print("BitsAndBytesConfig 4-bit config: ok")
    except Exception as exc:
        print(f"BitsAndBytesConfig 4-bit config failed: {exc}")
        return 3

    try:
        import bitsandbytes as bnb

        print("bitsandbytes:", getattr(bnb, "__version__", "imported"))
    except Exception as exc:
        print(f"bitsandbytes import failed: {exc}")
        print("On native Windows this is common. Use Colab/Ubuntu/WSL2 for 8B QLoRA if this fails.")
        return 4

    print("\nEnvironment looks ready for a small QLoRA smoke test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
