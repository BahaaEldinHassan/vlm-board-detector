# vlm-board-detector

`vlm-board-detector` is a cross-platform starter project for locating parts on an electronics training board using Qwen3-VL through llama.cpp. It is designed for Windows development now and Ubuntu 22.04 deployment later, with RealSense live depth available for robot-ready coordinates.

The first target camera is the Intel RealSense D435i. The first target model is `Qwen3-VL-8B-Instruct-GGUF` with llama.cpp:

- Language model: `Qwen3VL-8B-Instruct-Q4_K_M.gguf`
- Vision projector: `mmproj-Qwen3VL-8B-Instruct-Q8_0.gguf`

The project intentionally does not use YOLO. Qwen is used directly for component localization and structured JSON output.

## What this gives you

- OpenCV live preview from a RealSense RGB stream.
- CLI image and folder inference for saved board images.
- Qwen JSON parsing, box scaling, overlays, and retries.
- Pixel coordinates, RealSense camera-frame 3D coordinates, and transform-ready board/robot coordinates.
- JSONL and CSV exports for downstream robot-gripper use.
- Optional ROS2 Humble publisher on Ubuntu 22.04.
- A fine-tuning folder that explains the full LoRA/QLoRA path and provides starter scripts.

## Quick start on Windows

Install `uv` if it is not already available:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then set up the project:

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
uv sync --extra dev
uv run board-vlm check
```

Install or configure llama.cpp:

```powershell
uv run board-vlm setup-llama
uv run board-vlm download-model --model qwen3vl-8b-gguf
uv run board-vlm serve-model
```

In another terminal, run the camera UI:

```powershell
uv run board-vlm live --camera realsense
```

The live UI reloads the prompt template and target list every time you press `Space`.

Edit these files while the OpenCV window is open:

- `configs/prompts/board_detection.md`: the full instruction/schema prompt sent to Qwen.
- `configs/prompts/live_targets.txt`: the parts you want Qwen to find right now.

After editing either file, save it and press `Space` in the OpenCV window to run Qwen again with the new prompt. Press `R` if you only want to refresh the on-screen targets label before running inference.

OpenCV controls:

- `Space`: run Qwen on the current frame.
- `S`: save the current color image.
- `E`: export the latest detections.
- `R`: reload the on-screen target label from `live_targets.txt`.
- `Q`: quit.

For capture-only dataset collection without running the VLM, use:

```powershell
uv run board-vlm capture-manual --camera realsense
```

That opens a RealSense preview and saves one color image only when you press `S`.

Depth is not saved for labeling by default. If you explicitly want a depth replay bundle for debugging coordinates, add `--with-depth`.

## Quick start on Ubuntu 22.04

Ubuntu 22.04 is the target Linux server version. For ROS2, use ROS2 Humble.

```bash
cd vlm-board-detector
bash scripts/setup_ubuntu_22_04.sh
uv sync --extra dev
uv run board-vlm check
```

Build or install llama.cpp:

```bash
bash scripts/setup_llama_cpp.sh
uv run board-vlm download-model --model qwen3vl-8b-gguf
uv run board-vlm serve-model
```

Run on a folder of images if the server has no camera:

```bash
uv run board-vlm infer-folder data/raw/images --export data/exports/batch.jsonl
```

## Main commands

```bash
uv run board-vlm check
uv run board-vlm setup-llama
uv run board-vlm download-model --model qwen3vl-8b-gguf
uv run board-vlm serve-model
uv run board-vlm live --camera realsense
uv run board-vlm capture-manual --camera realsense
uv run board-vlm infer-image data/raw/images/Board.jpg --targets "bottom_left_knob, top_left_knob, right_knob, top_right_capacitor, middle_capacitor, blue_capacitor, black_box"
uv run board-vlm infer-folder data/raw/images --export data/exports/batch.jsonl
uv run board-vlm capture --camera realsense --save data/raw/captures
uv run board-vlm calibrate-board
uv run board-vlm ros-publish --input data/exports/latest_detection.json
```

`infer-capture` is only for captures made with `--with-depth`, because it needs a `*_metadata.json` file. Normal labeling captures are image-only and should use `infer-image` if you want model-assisted pre-labels.

## How coordinates work

Qwen returns 2D boxes. The project turns those boxes into robot-useful values:

1. Qwen outputs a normalized box on a 0-1000 scale.
2. The app scales the box to image pixels.
3. The default gripper pick point is the center of the box.
4. In live mode, the RealSense depth frame in memory provides a median depth near that pixel.
5. RealSense intrinsics convert pixel + depth into camera-frame XYZ metres.
6. Optional calibration transforms convert camera coordinates into board coordinates and robot coordinates.

Until you calibrate the board and robot, `board_xyz_mm` and `robot_xyz_m` remain `null`. Saved labeling images do not need depth files.

Example export:

```json
{
  "timestamp": "2026-04-24T10:15:00Z",
  "frame_id": "capture_000001",
  "image_size": {"width": 1280, "height": 720},
  "model": "Qwen/Qwen3-VL-8B-Instruct-GGUF",
  "objects": [
    {
      "label": "bottom_left_knob",
      "bbox_norm_1000": [210, 300, 390, 520],
      "bbox_px": [269, 216, 499, 374],
      "target_px": [384, 295],
      "depth_m": 0.62,
      "camera_xyz_m": [0.04, -0.02, 0.62],
      "board_xyz_mm": null,
      "robot_xyz_m": null,
      "source": "qwen3vl-8b-gguf"
    }
  ]
}
```

## Robot integration

JSON and CSV are the primary interface. They are stable and easy for another project to consume.

For ROS2 Humble on Ubuntu 22.04:

```bash
source /opt/ros/humble/setup.bash
uv run board-vlm ros-publish --input data/exports/latest_detection.json
```

V1 publishes the full detection payload as `std_msgs/String` on:

```text
/vlm_board_detector/targets
```

This avoids custom ROS message builds on Windows. A later ROS package can replace it with typed messages once the robot stack is settled.

## Label with Label Studio

Generate Label Studio tasks from saved captures/images:

```powershell
uv run python fine_tuning/scripts/prepare_label_studio_tasks.py --images data/raw/captures data/raw/images
```

Start Label Studio with local file serving enabled:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_label_studio.ps1
```

If you prefer plain pip/global Python, install and run it from this folder:

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
pip install label-studio
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=(Get-Location).Path
label-studio start --data-dir .label-studio
```

Then in the Label Studio browser UI:

1. Create a new project.
2. Paste the XML from `label_studio/board_bbox_config.xml` into the labeling setup.
3. Import `label_studio/tasks/board_tasks.json`.
4. Draw tight bounding boxes around the board parts.
5. Export annotations as **Label Studio JSON**, not YOLO/COCO/Pascal VOC, to `label_studio/exports/board_export.json`.

Convert the export into Qwen training annotations:

```powershell
uv run python fine_tuning/scripts/convert_label_studio_export.py --export label_studio/exports/board_export.json
```

Then split and convert to Qwen JSONL:

```powershell
uv run python fine_tuning/scripts/split_annotations.py --annotations data/annotations
uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/train --output fine_tuning/datasets/train.jsonl
uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/val --output fine_tuning/datasets/val.jsonl
uv run python fine_tuning/scripts/prepare_grounding_dataset.py --annotations fine_tuning/datasets/annotations/test --output fine_tuning/datasets/test.jsonl
```

## Fine-tuning for your board

Do not fine-tune GGUF directly. GGUF is the llama.cpp deployment format. Fine-tuning happens with the Hugging Face Qwen3-VL model, then the trained adapter is merged and converted back to GGUF.

Recommended workflow:

1. Capture 100-300 board images using the RealSense camera.
2. Vary lighting, angle, board position, knob rotation, and occlusion.
3. Label the parts you care about using the current Label Studio classes: `bottom_left_knob`, `top_left_knob`, `right_knob`, `top_right_capacitor`, `middle_capacitor`, `blue_capacitor`, and `black_box`.
4. Store corrected annotations in `data/annotations`.
5. Convert annotations to Qwen grounding conversations:
   - User prompt: `Locate bottom_left_knob, top_left_knob, right_knob, top_right_capacitor, middle_capacitor, blue_capacitor, and black_box.`
   - Assistant response: strict JSON with labels and boxes.
6. Train a LoRA or QLoRA adapter in `fine_tuning/`.
7. Evaluate held-out board images.
8. Merge adapter, convert to GGUF, quantize to Q4_K_M or Q5_K_M, then update `configs/models.yaml`.

For your 12 GB Windows GPU, start with 4B LoRA if you need local training. Use the Ubuntu server for 8B QLoRA if it has more VRAM. Inference remains Qwen3-VL-8B GGUF through llama.cpp.

## Public repo notes

This repo is safe to make public because model files, captures, exports, and generated datasets are ignored by git. Keep private board images out of commits unless you intentionally want to publish them.

The local folder is ready for:

```bash
git remote add origin https://github.com/BahaaEldinHassan/vlm-board-detector.git
git push -u origin main
```
