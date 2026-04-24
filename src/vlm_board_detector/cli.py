from __future__ import annotations

import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from vlm_board_detector.camera.realsense import RealSenseCamera, load_frame_bundle, save_frame_bundle
from vlm_board_detector.coordinates.geometry import apply_transform, load_enabled_transform, median_depth
from vlm_board_detector.detection import DetectionSet, parse_detection_response, scale_detection
from vlm_board_detector.export import write_csv, write_json, write_jsonl
from vlm_board_detector.settings import ROOT, app_config, models_config, prompt_text, resolve_path
from vlm_board_detector.vlm import LlamaCppClient, LlamaServerConfig, build_llama_server_command

app = typer.Typer(help="Qwen3-VL board-part localization with RealSense depth.")
console = Console()


@app.command()
def check() -> None:
    """Check OS, Python, CUDA hints, llama.cpp paths, model files, RealSense, and ROS2."""
    app_cfg = app_config()
    model_cfg = _model_cfg()
    table = Table(title="vlm-board-detector setup check")
    table.add_column("Item")
    table.add_column("Status")
    table.add_column("Detail")
    table.add_row("OS", "ok", f"{platform.system()} {platform.release()}")
    table.add_row("Python", "ok", sys.version.split()[0])
    table.add_row("uv", _ok(shutil.which("uv")), shutil.which("uv") or "not on PATH")
    table.add_row("nvidia-smi", _ok(shutil.which("nvidia-smi")), _nvidia_detail())
    server_binary = _server_binary(model_cfg)
    table.add_row("llama-server", _ok(server_binary.exists()), str(server_binary))
    model_path, mmproj_path = _model_paths(model_cfg)
    table.add_row("Qwen GGUF", _ok(model_path.exists()), str(model_path))
    table.add_row("mmproj GGUF", _ok(mmproj_path.exists()), str(mmproj_path))
    table.add_row("llama-server API", _ok(LlamaCppClient(app_cfg["runtime"]["llama_server_url"]).is_ready()), app_cfg["runtime"]["llama_server_url"])
    table.add_row("RealSense", _ok(_can_import("pyrealsense2")), "pyrealsense2 import")
    table.add_row("OpenCV", _ok(_can_import("cv2")), "cv2 import")
    table.add_row("ROS2 rclpy", _ok(_can_import("rclpy")), "optional, expected mainly on Ubuntu 22.04 + Humble")
    console.print(table)


@app.command("setup-llama")
def setup_llama() -> None:
    """Run the platform setup helper for llama.cpp."""
    script = resolve_path("scripts/setup_llama_cpp.ps1" if platform.system() == "Windows" else "scripts/setup_llama_cpp.sh")
    if platform.system() == "Windows":
        command = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script)]
    else:
        command = ["bash", str(script)]
    raise typer.Exit(subprocess.call(command, cwd=ROOT))


@app.command("download-model")
def download_model(
    model: Annotated[str, typer.Option(help="Model key from configs/models.yaml.")] = "qwen3vl-8b-gguf",
) -> None:
    """Download the configured Qwen3-VL GGUF model and mmproj from Hugging Face."""
    script = resolve_path("scripts/download_qwen3vl_gguf.py")
    command = [sys.executable, str(script), "--model", model]
    raise typer.Exit(subprocess.call(command, cwd=ROOT))


@app.command("serve-model")
def serve_model(
    model: Annotated[str, typer.Option(help="Model key from configs/models.yaml.")] = "qwen3vl-8b-gguf",
) -> None:
    """Start llama-server for the configured Qwen3-VL GGUF model."""
    cfg = _model_cfg(model)
    server_cfg = _llama_server_config(cfg)
    command = build_llama_server_command(server_cfg)
    console.print("Starting llama-server:")
    console.print(" ".join(command))
    raise typer.Exit(subprocess.call(command, cwd=ROOT))


@app.command("infer-image")
def infer_image(
    image: Annotated[Path, typer.Argument(help="Image path.")],
    targets: Annotated[str, typer.Option(help="Comma-separated targets to locate.")] = "",
    prompt_file: Annotated[Path, typer.Option(help="Prompt template file.")] = Path("configs/prompts/board_detection.md"),
    export: Annotated[Path | None, typer.Option(help="Optional JSON output path.")] = None,
) -> None:
    """Run Qwen inference on one image through a running llama-server."""
    record = run_image_inference(resolve_path(image), targets, prompt_file=resolve_path(prompt_file))
    export_paths = export_record(record, export)
    console.print_json(data=record)
    console.print(f"Exported: {', '.join(str(path) for path in export_paths)}")


@app.command("infer-capture")
def infer_capture(
    metadata: Annotated[Path, typer.Argument(help="RealSense capture metadata JSON.")],
    targets: Annotated[str, typer.Option(help="Comma-separated targets to locate.")] = "",
    prompt_file: Annotated[Path, typer.Option(help="Prompt template file.")] = Path("configs/prompts/board_detection.md"),
    export: Annotated[Path | None, typer.Option(help="Optional JSON output path.")] = None,
) -> None:
    """Run Qwen inference on a saved RealSense capture and include depth-derived coordinates."""
    metadata_path = resolve_path(metadata)
    bundle = load_frame_bundle(metadata_path)
    metadata_payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    image_path = Path(metadata_payload["color_path"])
    record = run_image_inference(image_path, targets, bundle=bundle, prompt_file=resolve_path(prompt_file))
    export_paths = export_record(record, export)
    console.print_json(data=record)
    console.print(f"Exported: {', '.join(str(path) for path in export_paths)}")


@app.command("infer-folder")
def infer_folder(
    folder: Annotated[Path, typer.Argument(help="Folder containing images.")],
    targets: Annotated[str, typer.Option(help="Comma-separated targets to locate.")] = "",
    prompt_file: Annotated[Path, typer.Option(help="Prompt template file.")] = Path("configs/prompts/board_detection.md"),
    export: Annotated[Path, typer.Option(help="JSONL output path.")] = Path("data/exports/batch.jsonl"),
) -> None:
    """Run Qwen inference on every image in a folder."""
    folder_path = resolve_path(folder)
    export_path = resolve_path(export)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text("", encoding="utf-8")
    for image_path in sorted(folder_path.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        record = run_image_inference(image_path, targets, prompt_file=resolve_path(prompt_file))
        write_jsonl(record, export_path, append=True)
        console.print(f"Processed {image_path.name}")
    console.print(f"Batch export: {export_path}")


@app.command()
def capture(
    camera: Annotated[str, typer.Option(help="Camera backend.")] = "realsense",
    save: Annotated[Path, typer.Option(help="Output capture directory.")] = Path("data/raw/captures"),
    with_depth: Annotated[bool, typer.Option(help="Also save depth .npy and metadata JSON.")] = False,
) -> None:
    """Save one RealSense color image, optionally with depth/metadata."""
    if camera != "realsense":
        raise typer.BadParameter("Only the realsense backend is implemented in v1.")
    cam = _camera_from_config()
    cam.start()
    try:
        bundle = cam.read()
        saved = save_frame_bundle(bundle, resolve_path(save), include_depth=with_depth)
        console.print_json(data=saved)
    finally:
        cam.stop()


@app.command("capture-manual")
def capture_manual(
    camera: Annotated[str, typer.Option(help="Camera backend.")] = "realsense",
    save: Annotated[Path, typer.Option(help="Output capture directory.")] = Path("data/raw/captures"),
    with_depth: Annotated[bool, typer.Option(help="Also save depth .npy and metadata JSON.")] = False,
) -> None:
    """Open a RealSense preview and save a color image only when S is pressed."""
    if camera != "realsense":
        raise typer.BadParameter("Only the realsense backend is implemented in v1.")
    import cv2

    output_dir = resolve_path(save)
    last_status = "S=save color image  Q=quit"
    cam = _camera_from_config()
    cam.start()
    console.print("Capture-only controls: S=save color image, Q=quit")
    try:
        while True:
            bundle = cam.read()
            frame = bundle.color.copy()
            _draw_capture_hud(frame, output_dir, last_status)
            cv2.imshow("vlm-board-detector capture", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")):
                saved = save_frame_bundle(bundle, output_dir, include_depth=with_depth)
                last_status = f"Saved {Path(saved['color']).name}"
                console.print(f"Saved capture: {saved['color']}")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


@app.command()
def live(
    camera: Annotated[str, typer.Option(help="Camera backend.")] = "realsense",
    targets: Annotated[str, typer.Option(help="Comma-separated targets. If set, overrides --targets-file.")] = "",
    targets_file: Annotated[Path, typer.Option(help="Live-edit targets file reloaded before each inference.")] = Path("configs/prompts/live_targets.txt"),
    prompt_file: Annotated[Path, typer.Option(help="Prompt template file reloaded before each inference.")] = Path("configs/prompts/board_detection.md"),
    with_depth: Annotated[bool, typer.Option(help="When pressing S, also save depth .npy and metadata JSON.")] = False,
) -> None:
    """Open an OpenCV preview. Press Space for inference, S to save, E to export, R to reload label, Q to quit."""
    if camera != "realsense":
        raise typer.BadParameter("Only the realsense backend is implemented in v1.")
    import cv2

    latest_record: dict | None = None
    last_status = "Space=infer  S=save  E=export  R=reload label  Q=quit"
    targets_path = resolve_path(targets_file)
    prompt_path = resolve_path(prompt_file)
    active_targets = _live_targets(targets, targets_path)
    cam = _camera_from_config()
    cam.start()
    console.print("OpenCV controls: Space=infer, S=save capture, E=export latest, R=reload target label, Q=quit")
    console.print(f"Prompt template: {prompt_path}")
    console.print(f"Live targets file: {targets_path}")
    try:
        while True:
            bundle = cam.read()
            frame = bundle.color.copy()
            if latest_record:
                _draw_objects(frame, latest_record.get("objects", []))
            _draw_hud(frame, active_targets, prompt_path, latest_record, last_status)
            cv2.imshow("vlm-board-detector", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("r"), ord("R")):
                active_targets = _live_targets(targets, targets_path)
                last_status = "Reloaded live targets/prompt label. Press Space to infer."
            if key in (ord("s"), ord("S")):
                saved = save_frame_bundle(
                    bundle,
                    resolve_path("data/raw/captures"),
                    include_depth=with_depth,
                )
                last_status = f"Saved capture: {Path(saved['color']).name}"
                console.print(f"Saved capture: {saved['color']}")
            if key == 32:
                active_targets = _live_targets(targets, targets_path)
                last_status = "Running Qwen inference..."
                temp_path = resolve_path(f"data/processed/frames/{bundle.frame_id}.jpg")
                temp_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(temp_path), bundle.color)
                latest_record = run_image_inference(temp_path, active_targets, bundle=bundle, prompt_file=prompt_path)
                last_status = f"Detected {len(latest_record.get('objects', []))} objects"
                console.print_json(data=latest_record)
            if key in (ord("e"), ord("E")) and latest_record:
                paths = export_record(latest_record, None)
                last_status = "Exported latest detections"
                console.print(f"Exported: {', '.join(str(path) for path in paths)}")
    finally:
        cam.stop()
        cv2.destroyAllWindows()


@app.command("calibrate-board")
def calibrate_board() -> None:
    """Explain the calibration files used for board and robot transforms."""
    console.print(
        "Edit configs/calibration/board_transform.yaml and robot_transform.yaml with measured 4x4 transforms. "
        "Leave enabled: false until calibration is ready."
    )


@app.command("ros-publish")
def ros_publish(
    input: Annotated[Path, typer.Option(help="Detection JSON file to publish.")] = Path("data/exports/latest_detection.json"),
    topic: Annotated[str, typer.Option(help="ROS2 topic.")] = "/vlm_board_detector/targets",
) -> None:
    """Publish a detection JSON file as std_msgs/String."""
    from vlm_board_detector.ros import publish_detection_json

    publish_detection_json(resolve_path(input), topic=topic, once=True)


def run_image_inference(
    image_path: Path,
    targets: str = "",
    bundle=None,
    prompt_file: Path | None = None,
) -> dict:
    app_cfg = app_config()
    runtime = app_cfg["runtime"]
    model_key = runtime["default_model"]
    client = LlamaCppClient(runtime["llama_server_url"], timeout_seconds=int(runtime["timeout_seconds"]))
    if not client.is_ready():
        raise RuntimeError(f"llama-server is not responding at {runtime['llama_server_url']}")

    prompt = build_prompt(targets or ", ".join(app_cfg["detection"]["default_targets"]), prompt_file)
    text = client.infer_image(
        image_path,
        prompt=prompt,
        model=model_key,
        max_tokens=int(runtime["max_tokens"]),
        temperature=float(runtime["temperature"]),
        top_p=float(runtime["top_p"]),
    )
    detections = parse_detection_response(text)
    width, height = _image_size(image_path)
    for detection in detections:
        scale_detection(detection, width=width, height=height)
    if bundle is not None:
        enrich_with_depth(detections, bundle)
    timestamp = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    detection_set = DetectionSet(
        frame_id=image_path.stem,
        image_path=str(_project_relative(image_path)),
        image_size={"width": width, "height": height},
        model="Qwen/Qwen3-VL-8B-Instruct-GGUF",
        timestamp=timestamp,
        objects=detections,
    )
    return detection_set.as_record()


def build_prompt(targets: str, prompt_file: Path | None = None) -> str:
    template = prompt_file.read_text(encoding="utf-8") if prompt_file else prompt_text()
    return f"{template}\n\nLocate these requested targets: {targets}."


def enrich_with_depth(detections, bundle) -> None:
    cfg = app_config()["coordinates"]
    radius = int(cfg["depth_patch_radius_px"])
    board_transform = load_enabled_transform(resolve_path("configs/calibration/board_transform.yaml"))
    robot_transform = load_enabled_transform(resolve_path("configs/calibration/robot_transform.yaml"))
    for detection in detections:
        if not detection.target_px:
            continue
        x, y = detection.target_px
        patch = bundle.depth[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
        depth = median_depth(patch.tolist(), float(cfg["min_depth_m"]), float(cfg["max_depth_m"]))
        if depth is None:
            continue
        detection.depth_m = depth
        from vlm_board_detector.coordinates import deproject_pixel_to_point

        detection.camera_xyz_m = deproject_pixel_to_point([x, y], depth, bundle.intrinsics)
        if board_transform:
            detection.board_xyz_mm = apply_transform(detection.camera_xyz_m, board_transform)
        if robot_transform:
            detection.robot_xyz_m = apply_transform(detection.camera_xyz_m, robot_transform)


def export_record(record: dict, explicit_json: Path | None) -> list[Path]:
    exports = app_config()["exports"]
    paths: list[Path] = []
    json_path = resolve_path(explicit_json or exports["latest_json"])
    jsonl_path = resolve_path(exports["latest_jsonl"])
    csv_path = resolve_path(exports["latest_csv"])
    paths.append(write_json(record, json_path))
    paths.append(write_jsonl(record, jsonl_path, append=True))
    paths.append(write_csv(record, csv_path, append=True))
    return paths


def _camera_from_config() -> RealSenseCamera:
    cfg = app_config()["camera"]
    return RealSenseCamera(
        color_width=int(cfg["color_width"]),
        color_height=int(cfg["color_height"]),
        color_fps=int(cfg["color_fps"]),
        depth_width=int(cfg["depth_width"]),
        depth_height=int(cfg["depth_height"]),
        depth_fps=int(cfg["depth_fps"]),
        align_depth_to_color=bool(cfg["align_depth_to_color"]),
    )


def _model_cfg(model: str = "qwen3vl-8b-gguf") -> dict:
    return models_config()["models"][model]


def _model_paths(cfg: dict) -> tuple[Path, Path]:
    local_dir = resolve_path(cfg["local_dir"])
    return local_dir / cfg["model_file"], local_dir / cfg["mmproj_file"]


def _server_binary(cfg: dict) -> Path:
    binary = cfg["llama"]["windows_server_binary"] if platform.system() == "Windows" else cfg["llama"]["linux_server_binary"]
    return resolve_path(binary)


def _llama_server_config(cfg: dict) -> LlamaServerConfig:
    model_path, mmproj_path = _model_paths(cfg)
    llama = cfg["llama"]
    return LlamaServerConfig(
        server_binary=_server_binary(cfg),
        model_path=model_path,
        mmproj_path=mmproj_path,
        host=str(llama["host"]),
        port=int(llama["port"]),
        ctx_size=int(llama["ctx_size"]),
        n_gpu_layers=int(llama["n_gpu_layers"]),
    )


def _can_import(module: str) -> bool:
    try:
        __import__(module)
        return True
    except Exception:
        return False


def _ok(value: bool | object) -> str:
    return "ok" if bool(value) else "missing"


def _nvidia_detail() -> str:
    if not shutil.which("nvidia-smi"):
        return "not on PATH"
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        return result.stdout.strip() or result.stderr.strip()
    except Exception as exc:
        return str(exc)


def _image_size(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def _project_relative(path: Path) -> Path:
    try:
        return path.resolve().relative_to(ROOT)
    except ValueError:
        return path.resolve()


def _draw_objects(frame, objects: list[dict]) -> None:
    import cv2

    for obj in objects:
        bbox = obj.get("bbox_px")
        if not bbox:
            continue
        x1, y1, x2, y2 = bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, obj.get("label", "object"), (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def _draw_hud(frame, targets: str, prompt_path: Path, latest_record: dict | None, status: str) -> None:
    import cv2

    detected = 0 if latest_record is None else len(latest_record.get("objects", []))
    lines = [
        "Qwen3-VL live board detector",
        f"Targets: {_shorten(targets, 90)}",
        f"Prompt: {prompt_path.name} | Last detections: {detected}",
        status,
    ]
    x, y = 12, 24
    for index, line in enumerate(lines):
        yy = y + index * 24
        cv2.putText(frame, line, (x + 1, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def _draw_capture_hud(frame, output_dir: Path, status: str) -> None:
    import cv2

    lines = [
        "RealSense manual dataset capture",
        f"Save folder: {_shorten(str(output_dir), 90)}",
        status,
    ]
    x, y = 12, 24
    for index, line in enumerate(lines):
        yy = y + index * 24
        cv2.putText(frame, line, (x + 1, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


def _live_targets(targets: str, targets_path: Path) -> str:
    if targets.strip():
        return targets.strip()
    if targets_path.exists():
        text = targets_path.read_text(encoding="utf-8").strip()
        if text:
            return " ".join(text.split())
    return ", ".join(app_config()["detection"]["default_targets"])


def _shorten(text: str, max_length: int) -> str:
    if len(text) <= max_length:
        return text
    return text[: max_length - 3].rstrip() + "..."


if __name__ == "__main__":
    app()
