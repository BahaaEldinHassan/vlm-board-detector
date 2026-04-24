# Label Studio Quickstart

## Open Label Studio From The VLM Folder

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
powershell -ExecutionPolicy Bypass -File scripts/start_label_studio.ps1
```

Manual version:

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
$env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED="true"
$env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=(Get-Location).Path
label-studio start --data-dir .label-studio
```

## Open From A Fresh Terminal

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
python --version
pip install label-studio
label-studio start --data-dir .label-studio
```

## Capture Images With The RealSense

```powershell
cd "C:\KTP Induction\Essex Lab\VLM\vlm-board-detector"
uv run board-vlm capture-manual --camera realsense
```

OpenCV keys:

- `S`: save one color image
- `Q`: quit

Captures are saved in:

```text
data/raw/captures/
```

Depth and metadata are not saved for labeling. If you explicitly need a replayable depth bundle for coordinate debugging, run:

```powershell
uv run board-vlm capture-manual --camera realsense --with-depth
```

## Create Label Studio Tasks

```powershell
uv run python fine_tuning/scripts/prepare_label_studio_tasks.py --images data/raw/captures
```

Import this file into Label Studio:

```text
label_studio/tasks/board_tasks.json
```

Use this labeling config:

```text
label_studio/board_bbox_config.xml
```

## Export And Convert Labels

Export from Label Studio as **native Label Studio JSON** to:

```text
label_studio/exports/board_export.json
```

Do not export as YOLO, COCO, Pascal VOC, or JSON-MIN for this workflow.

Convert the export:

```powershell
uv run python fine_tuning/scripts/convert_label_studio_export.py --export label_studio/exports/board_export.json
```

Converted training annotations are saved in:

```text
data/annotations/
```
