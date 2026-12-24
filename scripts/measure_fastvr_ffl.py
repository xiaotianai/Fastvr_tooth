#!/usr/bin/env python3
"""Measure FastVR's first-frame latency on the first causal streaming chunk.

FFL is measured from the first input frame becoming available until the first
super-resolved output chunk is ready in memory. Model loading is reported
separately. For file input, source-FPS frame accumulation is added to simulate a
real-time stream instead of treating all video frames as instantly available.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _quick_source_metadata(input_path: str, fps_override: float | None):
    """Get FPS/count without scanning an entire video."""
    import imageio
    from fastvr.inference.inputs import IMAGE_EXTS, VIDEO_EXTS
    from fastvr.inference.utils import normalize_fps

    extension = os.path.splitext(input_path)[1].lower()
    fallback_fps = fps_override or 30.0
    if os.path.isdir(input_path):
        count = sum(
            os.path.splitext(name)[1].lower() in IMAGE_EXTS
            for name in os.listdir(input_path)
        )
        return normalize_fps(fps_override, default=30.0), count or None
    if extension in IMAGE_EXTS:
        return normalize_fps(fps_override, default=30.0), 1
    if extension not in VIDEO_EXTS:
        raise ValueError(f"Unsupported input: {input_path}")

    reader = imageio.get_reader(input_path)
    try:
        metadata = reader.get_meta_data() or {}
        fps = normalize_fps(fps_override or metadata.get("fps"), default=fallback_fps)
        raw_count = metadata.get("nframes")
        try:
            count = int(raw_count)
            if count <= 0 or not math.isfinite(float(raw_count)):
                count = None
        except (TypeError, ValueError, OverflowError):
            count = None
        return fps, count
    finally:
        reader.close()


def _sync_device(device) -> None:
    import torch

    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _infer_first_stream_chunk(pipe, frames_rgb, config, *, final_input: bool):
    """Run the same first causal chunk used by the streaming CLI."""
    import numpy as np
    import torch
    from fastvr.inference.api import (
        _normalized_bcthw,
        _output_thwc,
        _prepare_inputs,
    )
    from fastvr.inference.inputs import next_4n_plus_1
    from fastvr.inference.memory import effective_options
    from fastvr.inference.pipeline import CAUSAL_SIZES
    from fastvr.inference.streaming import iter_streaming_outputs
    from fastvr.inference.utils import (
        crop_video_tensor_spatial,
        resize_video_tensor_spatial,
    )

    config = effective_options(config, getattr(pipe, "memory_policy", None))
    frames_tchw = (
        torch.from_numpy(np.stack(frames_rgb).astype(np.float32) / 255.0)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    input_count, plan, _, model_input = _prepare_inputs(pipe, frames_tchw, config)
    if final_input:
        target_count = next_4n_plus_1(input_count)
        padding = target_count - input_count
        if padding:
            model_input = torch.cat(
                [model_input, model_input[-1:].expand(padding, -1, -1, -1)], dim=0
            )

    first_input_frames = 4 * CAUSAL_SIZES[0]
    if not final_input and input_count < first_input_frames:
        raise ValueError(
            f"Need {first_input_frames} frames for a non-final first chunk, "
            f"received {input_count}."
        )
    model_video = _normalized_bcthw(
        model_input, device=pipe.device, dtype=pipe.torch_dtype
    )
    outputs = iter_streaming_outputs(
        pipe, config, iter([(model_video, final_input)])
    )
    try:
        decoded_parts = list(outputs)
    finally:
        outputs.close()
    if not decoded_parts:
        raise RuntimeError("FastVR did not emit an output for the first chunk.")

    decoded = torch.cat(decoded_parts, dim=2)[:, :, :input_count]
    decoded = crop_video_tensor_spatial(
        decoded, plan.processing_height, plan.processing_width
    )
    decoded = resize_video_tensor_spatial(
        decoded, plan.output_height, plan.output_width
    )
    return _output_thwc(decoded)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", required=False, default = '/mnt/workspace/tianlang/FastVR_tooth/FastVR_GPEN/outputs/stage2_GPEN_nogan/checkpoints/epoch-0-step-1700',help="FastVR checkpoint directory.")
    parser.add_argument("--input", required=True, help="Video, image, or image-sequence directory.")
    parser.add_argument("--low_memory", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--device", default=None, help="Optional model device, e.g. cuda:0.")
    parser.add_argument("--upscale", type=float, default=1.0)
    parser.add_argument("--target_short_edge", type=int, default=1024)
    parser.add_argument("--fps", type=float, default=None, help="Override source FPS for input pacing.")
    parser.add_argument("--denoise_tiling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=1,
        help="Unmeasured first-chunk warmups after model load (set 0 to include first inference overhead).",
    )
    parser.add_argument("--repeats", type=int, default=5, help="Measured first-chunk repetitions.")
    args = parser.parse_args(argv)
    if args.upscale <= 0 or args.target_short_edge <= 0:
        parser.error("--upscale and --target_short_edge must be positive")
    if args.fps is not None and args.fps <= 0:
        parser.error("--fps must be positive")
    if args.warmup_runs < 0 or args.repeats < 1:
        parser.error("--warmup_runs must be >=0 and --repeats must be >=1")
    return args


def run(args) -> None:
    import numpy as np
    from fastvr.inference.api import FastVRInferenceConfig, load_fastvr_pipeline
    from fastvr.inference.inputs import iter_input_frames
    from fastvr.inference.pipeline import CAUSAL_SIZES

    input_path = os.path.abspath(os.path.expanduser(args.input))
    metadata_start = time.perf_counter()
    source_fps, source_count = _quick_source_metadata(input_path, args.fps)
    metadata_ms = (time.perf_counter() - metadata_start) * 1000.0
    chunk_size = 4 * CAUSAL_SIZES[0]

    setup_start = time.perf_counter()
    pipe = load_fastvr_pipeline(
        args.ckpt_path,
        device=args.device,
        low_memory=args.low_memory,
    )
    setup_ms = (time.perf_counter() - setup_start) * 1000.0

    frames_rgb = []
    read_start = time.perf_counter()
    frame_source = iter_input_frames(input_path)
    source_exhausted = False
    try:
        for image, _ in frame_source:
            frames_rgb.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
            if len(frames_rgb) >= chunk_size:
                break
        else:
            source_exhausted = True
    finally:
        frame_source.close()
    if not frames_rgb:
        raise ValueError(f"No frames found in input: {input_path}")
    if any(frame.shape[:2] != frames_rgb[0].shape[:2] for frame in frames_rgb):
        raise ValueError("Input frames do not have consistent dimensions.")
    read_ms = (time.perf_counter() - read_start) * 1000.0
    final_input = source_exhausted or (
        source_count is not None and source_count <= len(frames_rgb)
    )

    config = FastVRInferenceConfig(
        upscale=args.upscale,
        target_short_edge=args.target_short_edge,
        streaming=True,
        enable_denoise_tiling=args.denoise_tiling,
        color_fix=None,
    )

    def infer_one_chunk() -> float:
        _sync_device(pipe.device)
        start = time.perf_counter()
        output = _infer_first_stream_chunk(
            pipe, frames_rgb, config, final_input=final_input
        )
        _sync_device(pipe.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if output.shape[0] == 0:
            raise RuntimeError("First output chunk is empty.")
        return elapsed_ms

    for index in range(args.warmup_runs):
        infer_one_chunk()
        print(f"[FFL] Warmup {index + 1}/{args.warmup_runs} complete")

    processing_ms = [infer_one_chunk() for _ in range(args.repeats)]
    median_processing_ms = statistics.median(processing_ms)
    p95_processing_ms = float(np.percentile(processing_ms, 95))

    # The causal model waits for its first input chunk. For a real-time source,
    # frame N arrives (N-1)/FPS after frame 1; with a local file we use the slower
    # of actual first-chunk read/decode time and that real-time acquisition span.
    simulated_input_buffer_ms = max(
        read_ms,
        max(len(frames_rgb) - 1, 0) * 1000.0 / float(source_fps),
    )
    median_ffl_ms = simulated_input_buffer_ms + median_processing_ms
    p95_ffl_ms = simulated_input_buffer_ms + p95_processing_ms

    print("[FastVR FFL] First-frame latency benchmark")
    print(f"  definition: first input frame available -> first SR output chunk ready in memory")
    print(f"  first causal chunk: {len(frames_rgb)}/{chunk_size} frames; source FPS={source_fps:.3f}")
    print(f"  metadata probe (excluded): {metadata_ms:.1f} ms")
    print(f"  model load/setup (excluded from warm FFL): {setup_ms:.1f} ms")
    print(f"  first chunk file read/decode: {read_ms:.1f} ms")
    print(f"  simulated real-time input buffering: {simulated_input_buffer_ms:.1f} ms")
    print(f"  first-chunk compute median (n={args.repeats}): {median_processing_ms:.1f} ms")
    print(f"  first-chunk compute p95: {p95_processing_ms:.1f} ms")
    print(f"  estimated warm end-to-end FFL median: {median_ffl_ms:.1f} ms")
    print(f"  estimated warm end-to-end FFL p95: {p95_ffl_ms:.1f} ms")
    print(f"  approximate process-start-to-first-output median: {metadata_ms + setup_ms + median_ffl_ms:.1f} ms")
    print("  note: includes frame buffering and VAE/DiT first-chunk inference; excludes video encoding.")
    pipe.clear_fastvr_stream()


def main(argv=None) -> None:
    args = _parse_args(argv)
    run(args)


if __name__ == "__main__":
    main()
