from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

from vlm_board_detector.settings import models_config, resolve_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3vl-8b-gguf")
    args = parser.parse_args()

    cfg = models_config()["models"][args.model]
    local_dir = resolve_path(cfg["local_dir"])
    local_dir.mkdir(parents=True, exist_ok=True)

    for filename in [cfg["model_file"], cfg["mmproj_file"]]:
        output = hf_hub_download(
            repo_id=cfg["repo_id"],
            filename=filename,
            local_dir=local_dir,
            local_dir_use_symlinks=False,
        )
        print(output)


if __name__ == "__main__":
    main()
