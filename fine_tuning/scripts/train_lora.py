from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Training entrypoint placeholder for Qwen3-VL LoRA/QLoRA.")
    parser.add_argument("--recipe", required=True)
    args = parser.parse_args()
    print(
        "This project keeps the recipe and dataset format ready, but the exact Qwen3-VL trainer depends on "
        "the chosen stack version. Use the recipe with Transformers + PEFT, MS-Swift, or LLaMA-Factory."
    )
    print(f"Recipe: {args.recipe}")


if __name__ == "__main__":
    main()
