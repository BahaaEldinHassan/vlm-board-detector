from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Documented merge hook for Qwen3-VL adapters.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print("Merge adapters with PEFT once the selected Qwen3-VL Transformers version is installed.")
    print(f"Base: {args.base_model}")
    print(f"Adapter: {args.adapter}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
