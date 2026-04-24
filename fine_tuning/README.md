# Fine-tuning Qwen3-VL for this board

Fine-tuning is separate from llama.cpp inference.

Do not train the GGUF files directly. GGUF is the deployment format used by llama.cpp. Train a LoRA or QLoRA adapter against the Hugging Face Qwen3-VL checkpoint, evaluate it, then merge and convert back to GGUF.

Useful references:

- Qwen3-VL Transformers support: https://huggingface.co/docs/transformers/main/model_doc/qwen3_vl
- Qwen3-VL fine-tuning overview: https://deepwiki.com/QwenLM/Qwen3-VL/7-fine-tuning
- Qwen3-VL dataset preparation: https://www.mintlify.com/QwenLM/Qwen3-VL/fine-tuning/dataset-preparation

## Practical board-only workflow

1. Capture images:

   ```powershell
   uv run board-vlm capture-manual --camera realsense
   ```

   Press `S` in the OpenCV window only when you want to save a frame. This does not run the VLM; it saves color images for labeling.

2. Generate Label Studio tasks:

   ```powershell
   uv run python fine_tuning/scripts/prepare_label_studio_tasks.py --images data/raw/captures data/raw/images
   ```

3. Start Label Studio:

   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts/start_label_studio.ps1
   ```

   Create a project, paste `label_studio/board_bbox_config.xml` into the labeling setup, and import `label_studio/tasks/board_tasks.json`.

4. Label the images yourself in Label Studio.

   Draw tight boxes around only the visible part. Use stable labels. If the exact component is not visible enough, skip it instead of guessing.

5. Export from Label Studio as **Label Studio JSON** to `label_studio/exports/board_export.json`.

   Use the native Label Studio JSON export. Do not choose YOLO, COCO, Pascal VOC, or brush-mask exports for this workflow.

6. Convert the Label Studio export to this repo's annotation format:

   ```powershell
   uv run python fine_tuning/scripts/convert_label_studio_export.py --export label_studio/exports/board_export.json
   ```

7. Split annotations:

   ```powershell
   uv run python fine_tuning/scripts/split_annotations.py --annotations data/annotations
   ```

8. Convert each split into Qwen fine-tuning JSONL:

   ```powershell
   uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/train --output fine_tuning/datasets/train.jsonl
   uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/val --output fine_tuning/datasets/val.jsonl
   uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/test --output fine_tuning/datasets/test.jsonl
   ```

9. Train with the official Qwen fine-tuning stack on Ubuntu 22.04 or a larger GPU machine.

   Use `fine_tuning/recipes/qwen3vl_4b_lora.yaml` for local/light experiments and `fine_tuning/recipes/qwen3vl_8b_qlora.yaml` on the Linux server if VRAM allows.

10. Evaluate, merge the adapter, convert to GGUF, and point `configs/models.yaml` at the fine-tuned GGUF.

## Optional model-assisted labeling

If you want Qwen's current predictions as pre-labels to correct in Label Studio, run inference first:

   ```powershell
   uv run board-vlm infer-image data/raw/captures/capture_000001_color.jpg --targets "bottom_left_knob, top_left_knob, right_knob, top_right_capacitor, middle_capacitor, blue_capacitor, black_box"
   ```

Then bootstrap `data/annotations`:

   ```powershell
   uv run python fine_tuning/scripts/bootstrap_annotations_from_export.py --export data/exports/latest_detection.json
   ```

Regenerate tasks with pre-labels:

   ```powershell
   uv run python fine_tuning/scripts/prepare_label_studio_tasks.py --images data/raw/captures data/raw/images --annotations data/annotations
   ```

## Dataset shape

The annotation you edit looks like this:

```json
{
  "image": "data/raw/captures/capture_000001_color.jpg",
  "objects": [
    {
      "label": "bottom_left_knob",
      "bbox_norm_1000": [210, 300, 390, 520]
    }
  ]
}
```

The Qwen training JSONL generated from it uses the official `image` + `conversations` structure and includes one `<image>` token in the human prompt.

## Recommended collection strategy

- Capture 100-300 images before first training.
- Vary light, board angle, camera height, and knob positions.
- Include near-misses and partial occlusions if the robot will see them.
- Keep a held-out validation set from a different capture session.
- Keep label names stable. Use exactly the Label Studio labels such as `bottom_left_knob`, `right_knob`, and `black_box`.

## Training strategy

- On the 12 GB Windows GPU, start with Qwen3-VL-4B LoRA if training locally.
- On the Ubuntu 22.04 server, use Qwen3-VL-8B QLoRA if the GPU has enough memory.
- Train adapters only first.
- Evaluate by label consistency and bounding-box IoU on held-out board images.
- Colab notebooks are in `fine_tuning/notebooks/`.
- Native Windows QLoRA depends on bitsandbytes working. Check it with `uv run python fine_tuning/scripts/local_qlora_env_check.py`.
- If the environment check passes, try a 4-bit model-load smoke test with `uv run python fine_tuning/scripts/local_qlora_model_smoke_test.py --model Qwen/Qwen3-VL-4B-Instruct`.
- To separate download time from model-load time, first run `uv run python fine_tuning/scripts/local_qlora_model_smoke_test.py --model Qwen/Qwen3-VL-4B-Instruct --download-only`.
- After the download finishes once, rerun with `--local-files-only` so it does not touch the network.
- The local smoke-test script disables Hugging Face Xet by default because Xet can stall on Windows/network combinations with large shards. For faster and more reliable downloads, log in with a Hugging Face read token before running the download.
- Local 8B QLoRA at full 1280x720 capture resolution is possible to load on the 12 GB GPU, but it sits at roughly 11.5 GB VRAM during training and can take many minutes per microbatch on Windows. Use it as a feasibility probe locally; prefer Colab/Linux for the actual 8B training run.

## Deployment strategy

1. Train adapter.
2. Test adapter with Transformers.
3. Merge adapter into base model if needed.
4. Convert merged checkpoint to GGUF using llama.cpp conversion tooling.
5. Quantize to Q4_K_M or Q5_K_M.
6. Update `configs/models.yaml`.
