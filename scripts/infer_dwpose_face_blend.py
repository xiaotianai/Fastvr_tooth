#!/usr/bin/env python3
"""Full-frame FastVR SR plus DWPose-cropped face restoration and feathered paste-back.

The script runs the trained FastVR model twice: once on the complete video (the
base SR result), and once on temporally aligned DWPose face crops. The crop result
is color-matched to the base SR face patch and softly composited back, so regions
outside faces still receive full-frame super-resolution.

Example:
  python3 scripts/infer_dwpose_face_blend.py \
    --ckpt_path checkpoints/FastVR \
    --input input.mp4 --output output_face_blend.mp4 \
    --dwpose_python /mnt/workspace/tianlang/TaoMate-FVSR/.mmcv/bin/python \
    --dwpose_model_dir /path/to/dwpose/models --dwpose_device cpu
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_READY_PREFIX = "FASTVR_FACE_READY:"
_RESULT_PREFIX = "FASTVR_FACE_RESULT:"
_POSE_FILES = {
    "det_config": "yolox_l_8xb8-300e_coco.py",
    "det_weights": "yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth",
    "pose_config": "rtmw-x_8xb320-270e_cocktail14-384x288.py",
    "pose_weights": "rtmw-x_simcc-cocktail14_pt-ucoco_270e-384x288-f840f204_20231122.pth",
}
# RTMW wholebody 133 keypoints, converted to the repository's 134 point layout.
_FACE_POINTS = tuple(range(24, 92))


def _worker_dwpose_main(argv: list[str]) -> int:
    """Serve face boxes from the isolated MMCV/MMPose Python environment."""
    import argparse
    import traceback

    import cv2
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--min-score", type=float, default=0.25)
    parser.add_argument("--padding", type=float, default=0.18)
    args = parser.parse_args(argv)

    try:
        detector, pose = _load_dwpose(args.model_dir, args.device)
    except Exception as error:
        print(
            _READY_PREFIX + json.dumps({"type": "error", "error": str(error)}),
            flush=True,
        )
        traceback.print_exc(file=sys.stderr)
        return 1

    print(
        _READY_PREFIX
        + json.dumps(
            {"type": "ready", "executable": sys.executable, "prefix": sys.prefix}
        ),
        flush=True,
    )
    for line in sys.stdin:
        try:
            request = json.loads(line)
            boxes = []
            for encoded in request.get("frames_jpeg", []):
                image_data = np.frombuffer(base64.b64decode(encoded), dtype=np.uint8)
                frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError("DWPose worker could not decode an input frame.")
                boxes.append(
                    _detect_face_box(
                        frame,
                        detector,
                        pose,
                        min_score=args.min_score,
                        padding=args.padding,
                    )
                )
            response = {"boxes": boxes}
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            response = {"error": str(error)}
        print(
            _RESULT_PREFIX
            + json.dumps(response, separators=(",", ":"), default=_json_default),
            flush=True,
        )
    return 0


def _load_dwpose(model_dir: Path, device: str):
    import cv2
    import torch
    from mmdet.apis import init_detector
    from mmpose.apis import init_model
    from mmpose.utils import adapt_mmdet_pipeline

    missing = [
        str(model_dir / filename)
        for filename in _POSE_FILES.values()
        if not (model_dir / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError("Missing DWPose files:\n" + "\n".join(missing))
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    detector = init_detector(
        str(model_dir / _POSE_FILES["det_config"]),
        str(model_dir / _POSE_FILES["det_weights"]),
        device=device,
    )
    detector.cfg = adapt_mmdet_pipeline(detector.cfg)
    pose = init_model(
        str(model_dir / _POSE_FILES["pose_config"]),
        str(model_dir / _POSE_FILES["pose_weights"]),
        device=device,
    )
    return detector, pose


def _dwpose_order(points, scores, width: int, height: int):
    import numpy as np

    info = np.concatenate((points, scores[..., None]), axis=-1)
    neck = info[:, [5, 6]].mean(axis=1)
    neck[:, 2] = ((scores[:, 5] > 0.5) & (scores[:, 6] > 0.5)) * 10
    info = np.insert(info, 17, neck, axis=1)
    source = [17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3]
    destination = [1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17]
    info[:, destination] = info[:, source]
    info = info[:1].astype("float32")
    info[..., 0] /= width
    info[..., 1] /= height
    info[..., 2] /= 10.0
    return info[0]


def _face_box_from_points(keypoints, width: int, height: int, min_score: float, padding: float):
    import numpy as np

    face = np.asarray(keypoints, dtype=np.float32)[list(_FACE_POINTS)]
    valid = face[:, 2] >= min_score
    if int(valid.sum()) < 10:
        return None
    # _dwpose_order returns normalized coordinates; convert to source pixels
    # before computing/padding the crop box.
    points = face[valid, :2].copy()
    points[:, 0] *= width
    points[:, 1] *= height
    x1, y1 = points.min(axis=0)
    x2, y2 = points.max(axis=0)
    box_w = max(float(x2 - x1), 1.0)
    box_h = max(float(y2 - y1), 1.0)

    # DWPose's 68 facial landmarks cover brows-to-jaw but not the forehead.
    # Add modest forehead/chin context, then use a face-like 0.8 width/height ratio.
    x1 -= box_w * padding
    x2 += box_w * padding
    y1 -= box_h * (padding + 0.28)
    y2 += box_h * padding
    center_x = float((x1 + x2) * 0.5)
    center_y = float((y1 + y2) * 0.5 - box_h * 0.04)
    expanded_w = max(float(x2 - x1), 1.0)
    expanded_h = max(float(y2 - y1), 1.0)
    target_ratio = 0.80
    crop_h = max(expanded_h, expanded_w / target_ratio)
    crop_w = crop_h * target_ratio
    x1 = max(0.0, center_x - crop_w * 0.5)
    x2 = min(float(width), center_x + crop_w * 0.5)
    y1 = max(0.0, center_y - crop_h * 0.5)
    y2 = min(float(height), center_y + crop_h * 0.5)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def _detect_face_box(frame, detector, pose, *, min_score: float, padding: float):
    import numpy as np
    import torch
    from mmdet.apis import inference_detector
    from mmpose.apis import inference_topdown
    from mmpose.evaluation.functional import nms
    from mmpose.structures import merge_data_samples

    height, width = frame.shape[:2]
    with torch.inference_mode():
        prediction = inference_detector(detector, frame).pred_instances.cpu().numpy()
        boxes = np.concatenate((prediction.bboxes, prediction.scores[:, None]), axis=1)
        boxes = boxes[(prediction.labels == 0) & (prediction.scores > 0.5)]
        boxes = boxes[nms(boxes, 0.7)]
        if len(boxes):
            best = int(np.argmax(boxes[:, 4]))
            results = inference_topdown(pose, frame, boxes[best : best + 1, :4])
        else:
            results = inference_topdown(pose, frame)
        if not results:
            return None
        instances = merge_data_samples(results).pred_instances
        points = instances.get("transformed_keypoints", instances.keypoints)
        scores = instances.keypoint_scores
        if hasattr(points, "detach"):
            points = points.detach().cpu().numpy()
        if hasattr(scores, "detach"):
            scores = scores.detach().cpu().numpy()
        points = _dwpose_order(np.asarray(points), np.asarray(scores), width, height)
    return _face_box_from_points(points, width, height, min_score, padding)


def _json_default(value):
    import numpy as np

    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot JSON-encode {type(value).__name__}.")


class DWPoseFaceClient:
    """Long-lived DWPose process isolated in the user's MMCV Python env."""

    def __init__(self, python: str, model_dir: str, *, device: str, min_score: float, padding: float):
        self.python = python
        self.model_dir = model_dir
        self.device = device
        self.min_score = min_score
        self.padding = padding
        self.process = None
        self.stdout_queue = None

    @staticmethod
    def _pump_stdout(stream, output_queue):
        for line in stream:
            output_queue.put(line)
        output_queue.put(None)

    def _read_protocol(self, timeout: float) -> dict:
        deadline = time.monotonic() + timeout
        while True:
            if self.process.poll() is not None and self.stdout_queue.empty():
                raise RuntimeError(
                    f"DWPose face worker exited with status {self.process.returncode}."
                )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"DWPose worker timed out after {timeout}s.")
            try:
                line = self.stdout_queue.get(timeout=remaining)
            except queue.Empty as error:
                raise TimeoutError(f"DWPose worker timed out after {timeout}s.") from error
            if line is None:
                try:
                    code = self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    code = self.process.poll()
                raise RuntimeError(f"DWPose face worker exited with status {code}.")
            line = line.strip()
            if line.startswith(_READY_PREFIX):
                return json.loads(line[len(_READY_PREFIX) :])
            if line.startswith(_RESULT_PREFIX):
                return json.loads(line[len(_RESULT_PREFIX) :])

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            return
        self.close()
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMP_NUM_THREADS", "1")
        command = [
            self.python,
            str(Path(__file__).resolve()),
            "--dwpose-worker",
            "--model-dir",
            self.model_dir,
            "--device",
            self.device,
            "--min-score",
            str(self.min_score),
            "--padding",
            str(self.padding),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        self.stdout_queue = queue.Queue()
        threading.Thread(
            target=self._pump_stdout,
            args=(self.process.stdout, self.stdout_queue),
            daemon=True,
            name="dwpose-face-stdout",
        ).start()
        ready = self._read_protocol(600)
        if ready.get("type") != "ready":
            raise RuntimeError(f"DWPose face worker failed to initialize: {ready}")
        print(
            f"[FaceBlend] DWPose ready: python={self.python}, "
            f"runtime_prefix={ready.get('prefix', 'unknown')}, device={self.device}"
        )

    def detect(self, frames_rgb, *, batch_size: int = 16):
        import cv2
        import numpy as np

        if not frames_rgb:
            return []
        self.start()
        boxes = []
        for start in range(0, len(frames_rgb), batch_size):
            batch = frames_rgb[start : start + batch_size]
            encoded_frames = []
            for rgb in batch:
                bgr = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
                ok, encoded = cv2.imencode(
                    ".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]
                )
                if not ok:
                    raise RuntimeError("Could not JPEG-encode a frame for DWPose.")
                encoded_frames.append(base64.b64encode(encoded).decode("ascii"))
            request = json.dumps({"frames_jpeg": encoded_frames}, separators=(",", ":"))
            self.process.stdin.write(request + "\n")
            self.process.stdin.flush()
            response = self._read_protocol(600)
            if "error" in response:
                raise RuntimeError(f"DWPose face worker: {response['error']}")
            batch_boxes = response.get("boxes")
            if not isinstance(batch_boxes, list) or len(batch_boxes) != len(batch):
                raise RuntimeError("DWPose face worker returned an invalid box list.")
            boxes.extend(batch_boxes)
        return boxes

    def close(self) -> None:
        process, self.process = self.process, None
        self.stdout_queue = None
        if process is None:
            return
        if process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def _smooth_face_boxes(boxes, alpha: float = 0.65, hold_missing: int = 3):
    import numpy as np

    smoothed = []
    previous = None
    missing = 0
    for box in boxes:
        if box is None:
            missing += 1
            if previous is not None and missing <= hold_missing:
                smoothed.append([float(value) for value in previous])
            else:
                previous = None
                smoothed.append(None)
            continue
        current = np.asarray(box, dtype=np.float32)
        if previous is not None:
            current = alpha * current + (1.0 - alpha) * previous
        previous = current
        missing = 0
        smoothed.append([float(value) for value in current])
    return smoothed


def _fill_missing_boxes(boxes):
    """Use nearest detections to keep the restoration crop clip temporally complete."""
    import numpy as np

    valid_indices = [index for index, box in enumerate(boxes) if box is not None]
    if not valid_indices:
        return [None] * len(boxes)
    filled = []
    for index, box in enumerate(boxes):
        if box is not None:
            filled.append(box)
        else:
            nearest = min(valid_indices, key=lambda candidate: abs(candidate - index))
            filled.append([float(value) for value in np.asarray(boxes[nearest])])
    return filled


def _context_box(box, image_width: int, image_height: int, context: float):
    import math

    x1, y1, x2, y2 = map(float, box)
    center_x, center_y = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    width = max((x2 - x1) * context, 2.0)
    height = max((y2 - y1) * context, 2.0)
    # DWPose face crops are normalized to a portrait 0.8 aspect ratio.
    ratio = 0.8
    height = max(height, width / ratio)
    width = height * ratio
    left = max(0, int(math.floor(center_x - width * 0.5)))
    right = min(image_width, int(math.ceil(center_x + width * 0.5)))
    top = max(0, int(math.floor(center_y - height * 0.5)))
    bottom = min(image_height, int(math.ceil(center_y + height * 0.5)))
    if right - left < 2 or bottom - top < 2:
        return None
    return [left, top, right, bottom]


def _feathered_ellipse(height: int, width: int, strength: float, feather: float):
    import numpy as np

    y = (np.arange(height, dtype=np.float32) + 0.5) / max(height, 1)
    x = (np.arange(width, dtype=np.float32) + 0.5) / max(width, 1)
    yy, xx = np.meshgrid(y, x, indexing="ij")
    radius = np.sqrt(((xx - 0.5) / 0.5) ** 2 + ((yy - 0.5) / 0.5) ** 2)
    feather = max(min(feather, 0.95), 1e-3)
    ramp = np.clip((1.0 - radius) / feather, 0.0, 1.0)
    alpha = strength * ramp * ramp * (3.0 - 2.0 * ramp)
    return alpha[..., None]


def _color_match_patch(restored, reference, corrector, device, method: str):
    import numpy as np
    import torch

    if method == "none":
        return restored
    if method == "match_histograms":
        try:
            from skimage.exposure import match_histograms
        except ImportError as error:
            raise RuntimeError(
                "--color_method match_histograms requires scikit-image; "
                "install it with `pip install scikit-image`."
            ) from error
        return match_histograms(
            restored, reference, channel_axis=-1
        ).astype(np.float32, copy=False)
    restored_tensor = (
        torch.from_numpy(np.ascontiguousarray(restored))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(2)
        .to(device=device, dtype=torch.float32)
        .mul(2.0)
        .sub(1.0)
    )
    reference_tensor = (
        torch.from_numpy(np.ascontiguousarray(reference))
        .permute(2, 0, 1)
        .unsqueeze(0)
        .unsqueeze(2)
        .to(device=device, dtype=torch.float32)
        .mul(2.0)
        .sub(1.0)
    )
    with torch.inference_mode():
        corrected = corrector(
            restored_tensor,
            reference_tensor,
            clip_range=(-1.0, 1.0),
            method=method,
        )
    corrected = (
        corrected[0, :, 0]
        .permute(1, 2, 0)
        .add(1.0)
        .mul(0.5)
        .clamp(0.0, 1.0)
        .cpu()
        .numpy()
    )
    return corrected.astype(np.float32, copy=False)


def _paste_face_restoration(
    base_video,
    face_video,
    context_boxes,
    valid_frames,
    input_width: int,
    input_height: int,
    *,
    strength: float,
    feather: float,
    color_method: str,
    device,
):
    import cv2
    import numpy as np
    import torch
    from fastvr.inference.color_fix import TorchColorCorrector

    output = np.asarray(base_video, dtype=np.float32).copy()
    face_video = np.asarray(face_video, dtype=np.float32)
    out_height, out_width = output.shape[1:3]
    scale_x = out_width / input_width
    scale_y = out_height / input_height
    corrector = TorchColorCorrector(levels=5) if color_method != "none" else None

    for index, box in enumerate(context_boxes):
        if not valid_frames[index]:
            continue
        left, top, right, bottom = box
        x1 = max(0, min(out_width, int(round(left * scale_x))))
        x2 = max(0, min(out_width, int(round(right * scale_x))))
        y1 = max(0, min(out_height, int(round(top * scale_y))))
        y2 = max(0, min(out_height, int(round(bottom * scale_y))))
        if x2 <= x1 or y2 <= y1:
            continue
        reference = output[index, y1:y2, x1:x2]
        restored = cv2.resize(
            face_video[index],
            (x2 - x1, y2 - y1),
            interpolation=cv2.INTER_CUBIC,
        )
        if corrector is not None:
            restored = _color_match_patch(
                restored, reference, corrector, device, color_method
            )
        alpha = _feathered_ellipse(y2 - y1, x2 - x1, strength, feather)
        output[index, y1:y2, x1:x2] = (
            restored * alpha + reference * (1.0 - alpha)
        )
    return np.clip(output, 0.0, 1.0)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=False, default='/mnt/workspace/tianlang/FastVR_tooth/FastVR_GPEN/outputs/stage2_GPEN_nogan/checkpoints/epoch-2-step-3846')
    parser.add_argument("--input", required=True, help="Video, image, or image-sequence directory.")
    parser.add_argument("--output", required=True, help="Output MP4 path.")
    parser.add_argument("--dwpose_python", required=False,default='/mnt/workspace/tianlang/TaoMate-FVSR/.mmcv/bin/python')
    parser.add_argument("--dwpose_model_dir", required=False,default='/mnt/workspace/tianlang/TaoMate-FVSR/models/dwpose')
    parser.add_argument("--dwpose_device", default="cuda")
    parser.add_argument("--dwpose_min_score", type=float, default=0.25)
    parser.add_argument("--dwpose_padding", type=float, default=0.18)
    parser.add_argument("--low_memory", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--upscale", type=float, default=1.0)
    parser.add_argument("--target_short_edge", type=int, default=1024)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--streaming", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--denoise_tiling", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--crop_width", type=int, default=512)
    parser.add_argument("--crop_height", type=int, default=640)
    parser.add_argument("--crop_context", type=float, default=1.15)
    parser.add_argument("--paste_strength", type=float, default=0.85)
    parser.add_argument("--mask_feather", type=float, default=0.24)
    parser.add_argument(
        "--color_method",
        choices=("none", "match_histograms", "adain", "wavelet"),
        default="match_histograms",
        help="Color-match the face crop to the full-frame SR patch before mask blending.",
    )
    parser.add_argument(
        "--save_face_video",
        action="store_true",
        help=(
            "Also save the FastVR output on the aligned face-crop sequence as "
            "<output_stem>_face_crop.mp4."
        ),
    )
    args = parser.parse_args(argv)
    if args.upscale <= 0 or args.target_short_edge <= 0:
        parser.error("--upscale and --target_short_edge must be positive")
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive when supplied")
    if args.crop_width < 64 or args.crop_height < 64:
        parser.error("face crop dimensions must be at least 64 pixels")
    if args.crop_width % 16 or args.crop_height % 16:
        parser.error("--crop_width and --crop_height must be divisible by 16")
    if args.crop_context < 1.0:
        parser.error("--crop_context must be >= 1")
    if not 0.0 <= args.paste_strength <= 1.0:
        parser.error("--paste_strength must be in [0, 1]")
    if not 0.01 <= args.mask_feather <= 0.95:
        parser.error("--mask_feather must be in [0.01, 0.95]")
    if not 0.0 <= args.dwpose_min_score <= 1.0:
        parser.error("--dwpose_min_score must be in [0, 1]")
    if not 0.0 <= args.dwpose_padding <= 2.0:
        parser.error("--dwpose_padding must be in [0, 2]")
    return args


def _run_inference(args) -> None:
    import numpy as np
    import torch
    from fastvr.inference.api import (
        FastVRInferenceConfig,
        enhance_video_tensor,
        load_fastvr_pipeline,
    )
    from fastvr.inference.inputs import VIDEO_EXTS, load_lq_frames
    from fastvr.inference.output import save_video_via_temp
    from fastvr.inference.utils import audio_source_path

    input_path = os.path.abspath(os.path.expanduser(args.input))
    output_path = os.path.abspath(os.path.expanduser(args.output))
    if input_path == output_path:
        raise ValueError("Output path must differ from input path.")
    loaded = load_lq_frames(input_path)
    frames_pil, source_fps, frame_count, input_height, input_width, _ = loaded
    if not frames_pil:
        raise ValueError(f"No input frames found: {input_path}")
    fps = args.fps or source_fps
    frames_rgb = [
        np.asarray(frame.convert("RGB"), dtype=np.uint8) for frame in frames_pil
    ]
    if any(frame.shape[:2] != (input_height, input_width) for frame in frames_rgb):
        raise ValueError("All frames in the input must have the same dimensions.")
    del frames_pil
    print(
        f"[FaceBlend] Input: {frame_count} frames, {input_width}x{input_height}, "
        f"{fps:g} fps"
    )

    client = DWPoseFaceClient(
        args.dwpose_python,
        args.dwpose_model_dir,
        device=args.dwpose_device,
        min_score=args.dwpose_min_score,
        padding=args.dwpose_padding,
    )
    try:
        raw_boxes = client.detect(frames_rgb)
    finally:
        client.close()
    boxes = _smooth_face_boxes(raw_boxes)
    valid_frames = [box is not None for box in boxes]
    valid_count = sum(valid_frames)
    print(f"[FaceBlend] DWPose face boxes: {valid_count}/{len(boxes)} frames")

    pipe = load_fastvr_pipeline(
        args.ckpt_path,
        low_memory=args.low_memory,
    )
    config = FastVRInferenceConfig(
        upscale=args.upscale,
        target_short_edge=args.target_short_edge,
        streaming=args.streaming,
        enable_denoise_tiling=args.denoise_tiling,
        color_fix=None,
        vsr_target_timestep = 499
    )

    frames_t = torch.from_numpy(np.stack(frames_rgb).astype(np.float32) / 255.0)
    print("[FaceBlend] Running full-frame FastVR super-resolution...")
    base_video = enhance_video_tensor(pipe, frames_t, config)
    del frames_t
    audio_path = audio_source_path(input_path, VIDEO_EXTS)
    if valid_count:
        filled_boxes = _fill_missing_boxes(boxes)
        context_boxes = []
        crop_frames = []
        import cv2

        for frame, box in zip(frames_rgb, filled_boxes):
            context_box = _context_box(
                box,
                input_width,
                input_height,
                context=args.crop_context,
            )
            if context_box is None:
                raise RuntimeError("A DWPose face crop was empty after clipping.")
            left, top, right, bottom = context_box
            crop = frame[top:bottom, left:right]
            crop = cv2.resize(
                crop,
                (args.crop_width, args.crop_height),
                interpolation=cv2.INTER_CUBIC,
            )
            context_boxes.append(context_box)
            crop_frames.append(crop)
        crop_tensor = torch.from_numpy(
            np.stack(crop_frames).astype(np.float32) / 255.0
        )
        print(
            f"[FaceBlend] Running face-crop FastVR: "
            f"{args.crop_width}x{args.crop_height}"
        )
        restored_faces = enhance_video_tensor(pipe, crop_tensor, config)
        del crop_tensor, crop_frames
        if args.save_face_video:
            output_stem, _ = os.path.splitext(output_path)
            face_output_path = f"{output_stem}_face_crop.mp4"
            save_video_via_temp(
                list(restored_faces.numpy()),
                face_output_path,
                fps=float(fps),
                audio_source_path=None,
            )
            print(f"[FaceBlend] Saved face-crop-only SR: {face_output_path}")
        device = pipe.device
        output = _paste_face_restoration(
            base_video.numpy(),
            restored_faces.numpy(),
            context_boxes,
            valid_frames,
            input_width,
            input_height,
            strength=args.paste_strength,
            feather=args.mask_feather,
            color_method=args.color_method,
            device=device,
        )
    else:
        print("[FaceBlend] No face boxes detected; using full-frame SR only.")
        output = base_video.numpy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    # audio_path = audio_source_path(input_path, VIDEO_EXTS)
    save_video_via_temp(
        list(output),
        output_path,
        fps=float(fps),
        audio_source_path=None,
    )
    print(f"[FaceBlend] Saved: {output_path}")
    if getattr(pipe, "lightweight_vae", None) is not None:
        pipe.clear_fastvr_stream()


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--dwpose-worker":
        raise SystemExit(_worker_dwpose_main(argv[1:]))
    args = _parse_args(argv)
    _run_inference(args)


if __name__ == "__main__":
    main()
