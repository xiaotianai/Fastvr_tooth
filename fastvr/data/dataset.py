"""JSONL video dataset used by FastVR training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from fastvr.data.degradation import RealVSRDegradationHelper
from fastvr.data.operators import ImageCropAndResize, LoadVideo
from fastvr.training.config import DatasetConfig, DegradationConfig, GPENConfig


class GPENEnhancementError(RuntimeError):
    """A GPEN-specific error that should not be retried as a bad video sample."""


class FastVRVideoDataset(torch.utils.data.Dataset):
    """Load clips and optionally replace HQ targets with in-memory GPEN output."""

    def __init__(
        self,
        config: DatasetConfig,
        degradation: DegradationConfig,
        gpen: GPENConfig | None = None,
        device: torch.device | str | None = None,
        gpen_preview_path: str | Path | None = None,
        save_gpen_preview: bool = False,
    ):
        metadata_path = Path(config.jsonl_path)
        if metadata_path.suffix.lower() != ".jsonl":
            raise ValueError(f"FastVR training metadata must be JSONL: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as stream:
            self.records = [json.loads(line) for line in stream if line.strip()]
        if not self.records:
            raise ValueError(f"Training metadata contains no samples: {metadata_path}")

        self.video_key = config.video_key
        for line_number, record in enumerate(self.records, 1):
            if not isinstance(record, dict):
                raise ValueError(
                    f"Training metadata line {line_number} must be a JSON object."
                )
            video_path = record.get(self.video_key)
            if not video_path:
                raise ValueError(
                    f"Training metadata line {line_number} is missing "
                    f"{self.video_key!r}."
                )
            if not Path(str(video_path)).is_absolute():
                raise ValueError(
                    f"Training metadata line {line_number} must use an absolute "
                    f"{self.video_key} path: {video_path}"
                )

        self.repeat = config.repeat
        self.gpen_config = gpen
        # Accelerator supplies the rank-local device (e.g. cuda:1 on rank 1).
        # ModelScope must use this device for both weights and preprocessed input.
        self.training_device = torch.device(device) if device is not None else None
        self._gpen_device: torch.device | None = None
        self.gpen_preview_path = (
            Path(gpen_preview_path) if gpen_preview_path is not None else None
        )
        self.save_gpen_preview = (
            save_gpen_preview and self.gpen_preview_path is not None
        )
        self._gpen_preview_saved = False
        # Keep a single in-memory ModelScope pipeline per training rank.
        self.requires_single_process = gpen is not None
        self._gpen_pipeline = None
        self._gpen_output_key = None
        self.degradation = RealVSRDegradationHelper(degradation.config_path)
        self.video_loader = LoadVideo(
            config.num_frames,
            time_division_factor=4,
            time_division_remainder=1,
            frame_processor=ImageCropAndResize(
                config.height,
                config.width,
                config.max_pixels,
                height_division_factor=32,
                width_division_factor=32,
            ),
            interval_list=list(config.interval_list) if config.interval_list else None,
        )

    def __getitem__(self, data_id: int):
        last_error: Exception | None = None
        for attempt in range(5):
            index = (data_id + attempt) % len(self.records)
            record = self.records[index].copy()
            try:
                video_path = str(record[self.video_key])
                loader_input = record.copy()
                loader_input["__data_path__"] = video_path
                frames = self.video_loader(loader_input)
                frame_array = np.stack(
                    [np.asarray(frame, dtype=np.uint8) for frame in frames]
                )
                hq_video, lq_video = self.degradation(frame_array)
                if self.gpen_config is not None:
                    # Keep LQ generated from the original HQ. GPEN transforms
                    # only the supervision target, entirely in memory. A GPEN
                    # setup/device error is deterministic, so do not retry other
                    # records and obscure the real cause.
                    try:
                        hq_video = self._enhance_hq_with_gpen(hq_video)
                    except Exception as error:
                        raise GPENEnhancementError(
                            f"GPEN target enhancement failed for sample {index}: {error}"
                        ) from error
                return {"hq_video": hq_video, "lq_video": lq_video}
            except GPENEnhancementError:
                raise
            except Exception as error:
                last_error = error
                print(
                    f"[FastVR] Failed to load sample {index} "
                    f"(attempt {attempt + 1}/5): {error}"
                )
        raise RuntimeError(
            f"Failed to load training sample {data_id} after 5 attempts."
        ) from last_error

    def _get_gpen_pipeline(self):
        if self._gpen_pipeline is None:
            if self.gpen_config is None:
                raise RuntimeError("GPEN target enhancement is not enabled.")
            try:
                from modelscope.outputs import OutputKeys
                from modelscope.pipelines import pipeline
                from modelscope.utils.constant import Tasks
            except ImportError as error:
                raise RuntimeError(
                    "GPEN target enhancement requires ModelScope. Install it with "
                    "`pip install -e '.[gpen]'`."
                ) from error

            self._gpen_device = self._resolve_gpen_device()
            kwargs = {
                "model": self.gpen_config.model,
                # ModelScope accepts device strings such as "cuda:1". Passing
                # the rank-local device avoids its default-to-cuda:0 behavior.
                "device": str(self._gpen_device),
            }
            self._gpen_output_key = OutputKeys.OUTPUT_IMG

            # Some ModelScope model implementations create intermediate tensors
            # with .cuda() and therefore rely on PyTorch's current CUDA device.
            # The context makes creation rank-local without changing the current
            # device used by the rest of the training process.
            if self._gpen_device.type == "cuda":
                with torch.cuda.device(self._gpen_device):
                    self._gpen_pipeline = pipeline(
                        Tasks.image_portrait_enhancement,
                        **kwargs,
                    )
            else:
                self._gpen_pipeline = pipeline(
                    Tasks.image_portrait_enhancement,
                    **kwargs,
                )
            print(
                "[FastVR] Loaded GPEN target enhancer: "
                f"{self.gpen_config.model}; device={self._gpen_device}"
            )
        return self._gpen_pipeline

    def _resolve_gpen_device(self) -> torch.device:
        """Resolve GPEN's device, defaulting to this DDP rank's GPU."""
        configured = self.gpen_config.device if self.gpen_config is not None else None
        if configured is None or configured.strip().lower() in {
            "", "auto", "gpu", "cuda"
        }:
            device = self.training_device
            if device is None:
                device = (
                    torch.device("cuda", torch.cuda.current_device())
                    if torch.cuda.is_available()
                    else torch.device("cpu")
                )
        else:
            normalized = configured.strip().lower()
            if normalized.startswith("gpu:"):
                normalized = "cuda:" + normalized.split(":", 1)[1]
            elif normalized == "gpu":
                normalized = "cuda"
            device = torch.device(normalized)

        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    f"GPEN was assigned to {device}, but CUDA is unavailable."
                )
            if device.index is None:
                index = (
                    self.training_device.index
                    if self.training_device is not None
                    and self.training_device.type == "cuda"
                    and self.training_device.index is not None
                    else torch.cuda.current_device()
                )
                device = torch.device("cuda", index)
        return device

    def _enhance_hq_with_gpen(self, hq_video: torch.Tensor) -> torch.Tensor:
        """Enhance each HQ target frame in memory and restore its original size."""
        import cv2

        enhancer = self._get_gpen_pipeline()
        enhanced_frames = []
        for frame in hq_video:
            rgb = (
                frame.detach().float().clamp(0, 1)
                .permute(1, 2, 0)
                .mul(255)
                .round()
                .byte()
                .cpu()
                .numpy()
            )
            height, width = rgb.shape[:2]
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if self._gpen_device is not None and self._gpen_device.type == "cuda":
                # Keep ModelScope's tensor preprocessing and model forward on the
                # same rank-local CUDA device, even if its code calls .cuda().
                with torch.cuda.device(self._gpen_device):
                    result = enhancer(bgr)
            else:
                result = enhancer(bgr)
            if not isinstance(result, dict) or self._gpen_output_key not in result:
                raise RuntimeError(
                    "ModelScope GPEN returned no OutputKeys.OUTPUT_IMG result."
                )
            output = result[self._gpen_output_key]

            if isinstance(output, torch.Tensor):
                output = output.detach().cpu().numpy()
                if output.ndim == 3 and output.shape[0] in (1, 3, 4):
                    output = np.transpose(output, (1, 2, 0))
            elif hasattr(output, "convert"):
                # PIL images are RGB; normalize through BGR for the common path.
                output = np.asarray(output.convert("RGB"))
                output = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)
            else:
                output = np.asarray(output)

            if output.ndim == 2:
                output = cv2.cvtColor(output, cv2.COLOR_GRAY2BGR)
            if output.ndim != 3 or output.shape[-1] < 3:
                raise ValueError(f"Unexpected GPEN image output shape: {output.shape}.")
            output = output[..., :3]
            if output.dtype != np.uint8:
                output = np.nan_to_num(output)
                if output.size and float(output.max()) <= 1.0:
                    output = output * 255.0
                output = np.clip(output, 0, 255).astype(np.uint8)
            if output.shape[:2] != (height, width):
                output = cv2.resize(
                    output, (width, height), interpolation=cv2.INTER_CUBIC
                )

            if self.save_gpen_preview and not self._gpen_preview_saved:
                self._save_gpen_preview(cv2, bgr, output)

            # The supplied ModelScope example writes OUTPUT_IMG with cv2.imwrite,
            # so ndarray results are interpreted as BGR and converted to FastVR RGB.
            enhanced_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)
            enhanced_frames.append(
                torch.from_numpy(enhanced_rgb.copy()).permute(2, 0, 1).float() / 255.0
            )
        return torch.stack(enhanced_frames, dim=0).clamp(0, 1)

    def _save_gpen_preview(
        self, cv2, original_bgr: np.ndarray, enhanced_bgr: np.ndarray
    ) -> None:
        """Write one original-vs-GPEN frame comparison for visual verification."""
        assert self.gpen_preview_path is not None
        height, width = original_bgr.shape[:2]
        header_height = 36
        preview = np.full(
            (height + header_height, width * 2, 3), 32, dtype=np.uint8
        )
        preview[header_height:, :width] = original_bgr
        preview[header_height:, width:] = enhanced_bgr
        cv2.putText(
            preview,
            "Original HQ",
            (12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            preview,
            "GPEN enhanced HQ",
            (width + 12, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        self.gpen_preview_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(self.gpen_preview_path), preview):
            raise RuntimeError(
                f"Could not write GPEN preview to {self.gpen_preview_path}."
            )
        self._gpen_preview_saved = True
        print(f"[FastVR] Saved one GPEN HQ preview: {self.gpen_preview_path}")

    def close(self) -> None:
        # ModelScope has no common pipeline close API; dropping the reference lets
        # its model/device resources be released with the training process.
        self._gpen_pipeline = None

    def __len__(self) -> int:
        return len(self.records) * self.repeat
