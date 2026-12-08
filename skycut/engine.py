from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


def resource_path(relative: str) -> Path:
    """Return a path that works both from source and from a PyInstaller bundle."""
    bundle_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return bundle_root / relative


@dataclass(frozen=True)
class ProcessOptions:
    sensitivity: int = 55
    feather: int = 3
    mode: str = "connected"


class SkySegmentationEngine:
    """ONNX sky segmentation with a deterministic computer-vision fallback."""

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path) if model_path else resource_path(
            "models/skyseg_fp16.onnx"
        )
        self._session = None
        self._model_error: str | None = None

    @property
    def model_available(self) -> bool:
        return self.model_path.is_file()

    @property
    def backend_name(self) -> str:
        if self._session is not None:
            return "离线 AI 模型"
        if self.model_available and self._model_error is None:
            return "离线 AI 模型（待载入）"
        return "智能颜色回退"

    def _load_model(self) -> None:
        if self._session is not None or self._model_error is not None:
            return
        if not self.model_available:
            self._model_error = "未找到模型文件"
            return
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = max(1, min(4, (cv2.getNumberOfCPUs() or 2) - 1))
            self._session = ort.InferenceSession(
                str(self.model_path),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # App must remain usable if a machine rejects ORT.
            self._model_error = str(exc)

    @staticmethod
    def _normalized(raw: np.ndarray) -> np.ndarray:
        raw = np.nan_to_num(raw.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        lo = float(np.percentile(raw, 0.5))
        hi = float(np.percentile(raw, 99.5))
        if hi - lo < 1e-6:
            return np.clip(raw, 0.0, 1.0)
        return np.clip((raw - lo) / (hi - lo), 0.0, 1.0)

    def _onnx_score(
        self, rgb: np.ndarray, selection: tuple[int, int, int, int]
    ) -> np.ndarray | None:
        self._load_model()
        if self._session is None:
            return None

        image = cv2.resize(rgb, (320, 320), interpolation=cv2.INTER_AREA)
        x = image.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        x = np.transpose(x, (2, 0, 1))[None, ...]
        input_meta = self._session.get_inputs()[0]
        if "float16" in input_meta.type:
            x = x.astype(np.float16)

        output_name = self._session.get_outputs()[0].name
        raw = self._session.run([output_name], {input_meta.name: x})[0]
        raw = np.asarray(raw).squeeze()
        while raw.ndim > 2:
            raw = raw[0]
        score = self._normalized(raw)
        score = cv2.resize(
            score, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_CUBIC
        )
        score = np.clip(score, 0.0, 1.0)

        # Different exports use opposite foreground polarity. The user's rectangle
        # is a reliable semantic hint: its sky score should exceed the rest.
        x1, y1, x2, y2 = selection
        roi = score[y1:y2, x1:x2]
        outside = np.ones(score.shape, dtype=bool)
        outside[y1:y2, x1:x2] = False
        roi_mean = float(np.mean(roi)) if roi.size else 0.5
        out_mean = float(np.mean(score[outside])) if np.any(outside) else 0.5
        if abs(roi_mean - out_mean) < 0.025:
            band = max(1, score.shape[0] // 6)
            if float(np.mean(score[:band])) < float(np.mean(score[-band:])):
                score = 1.0 - score
        elif roi_mean < out_mean:
            score = 1.0 - score
        return score

    @staticmethod
    def _fallback_score(
        rgb: np.ndarray, selection: tuple[int, int, int, int]
    ) -> np.ndarray:
        """Estimate sky likelihood from color, smoothness and user-selected samples."""
        h, w = rgb.shape[:2]
        small_scale = min(1.0, 900.0 / max(h, w))
        if small_scale < 1.0:
            work = cv2.resize(
                rgb,
                (max(1, round(w * small_scale)), max(1, round(h * small_scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            work = rgb

        f = work.astype(np.float32) / 255.0
        hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue = hsv[..., 0] / 179.0
        sat = hsv[..., 1] / 255.0
        val = hsv[..., 2] / 255.0
        red, green, blue = f[..., 0], f[..., 1], f[..., 2]

        blue_hue = np.exp(-((hue - 0.58) / 0.16) ** 2)
        blue_dominance = np.clip((blue - red + 0.12) / 0.38, 0.0, 1.0)
        blue_sky = blue_hue * (0.35 + 0.65 * sat) * (0.35 + 0.65 * val)
        blue_sky *= 0.45 + 0.55 * blue_dominance

        gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)) / 255.0
        smooth = np.exp(-4.5 * cv2.GaussianBlur(lap, (0, 0), 2.0))
        cloud_sky = np.clip((val - 0.48) / 0.42, 0.0, 1.0)
        cloud_sky *= np.clip((0.48 - sat) / 0.48, 0.0, 1.0) * smooth

        y_prior = np.linspace(1.0, 0.25, work.shape[0], dtype=np.float32)[:, None]
        base = np.maximum(blue_sky, cloud_sky * (0.55 + 0.45 * y_prior))

        # Learn a broad color distribution from the mouse rectangle.
        x1, y1, x2, y2 = selection
        sx1, sx2 = round(x1 * small_scale), round(x2 * small_scale)
        sy1, sy2 = round(y1 * small_scale), round(y2 * small_scale)
        sx1, sy1 = max(0, sx1), max(0, sy1)
        sx2, sy2 = min(work.shape[1], sx2), min(work.shape[0], sy2)
        lab = cv2.cvtColor(work, cv2.COLOR_RGB2LAB).astype(np.float32)
        samples = lab[sy1:sy2, sx1:sx2].reshape(-1, 3)
        if samples.shape[0] >= 16:
            # Robust percentiles reduce contamination if the box crosses a skyline.
            center = np.median(samples, axis=0)
            scale = np.percentile(np.abs(samples - center), 75, axis=0) + np.array(
                [12.0, 8.0, 8.0], dtype=np.float32
            )
            distance = np.sqrt(np.sum(((lab - center) / scale) ** 2, axis=2))
            sample_similarity = np.exp(-0.5 * distance**2)
            base = np.maximum(base, sample_similarity * (0.55 + 0.45 * y_prior))

        score = np.clip(base * (0.72 + 0.28 * smooth), 0.0, 1.0)
        if small_scale < 1.0:
            score = cv2.resize(score, (w, h), interpolation=cv2.INTER_CUBIC)
        return np.clip(score, 0.0, 1.0)

    @staticmethod
    def _selection_mask(
        shape: tuple[int, int], selection: tuple[int, int, int, int]
    ) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        x1, y1, x2, y2 = selection
        mask[y1:y2, x1:x2] = 1
        return mask

    @staticmethod
    def _connected_to_selection(
        candidate: np.ndarray, selection_mask: np.ndarray
    ) -> np.ndarray:
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            candidate.astype(np.uint8), connectivity=8
        )
        if count <= 1:
            return candidate
        touched = np.unique(labels[(candidate > 0) & (selection_mask > 0)])
        touched = touched[touched != 0]
        if touched.size == 0:
            return np.zeros_like(candidate, dtype=bool)
        keep = np.isin(labels, touched)
        # Ignore tiny specks even when the rectangle happens to cross them.
        min_area = max(9, candidate.size // 500_000)
        valid_labels = [label for label in touched if stats[label, cv2.CC_STAT_AREA] >= min_area]
        return keep & np.isin(labels, valid_labels)

    def process(
        self,
        rgb: np.ndarray,
        selection: tuple[int, int, int, int],
        options: ProcessOptions,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, float | str]]:
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("图像必须是 RGB 三通道格式")
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = selection
        x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
        y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
        if x2 - x1 < 3 or y2 - y1 < 3:
            raise ValueError("框选范围太小，请重新拖动框选天空")
        selection = (x1, y1, x2, y2)

        score = self._onnx_score(rgb, selection)
        used_ai = score is not None
        if score is None:
            score = self._fallback_score(rgb, selection)

        sensitivity = int(np.clip(options.sensitivity, 0, 100))
        threshold = 0.78 - sensitivity * 0.0053
        selection_mask = self._selection_mask((h, w), selection)

        # A slightly more permissive threshold inside the hint makes sure the
        # desired connected sky component receives a seed.
        adaptive_threshold = np.full((h, w), threshold, dtype=np.float32)
        adaptive_threshold[selection_mask > 0] = max(0.18, threshold - 0.08)
        candidate = score >= adaptive_threshold

        kernel_size = 3 if min(h, w) < 1800 else 5
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        candidate = cv2.morphologyEx(
            candidate.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=1
        ).astype(bool)

        if options.mode == "selection":
            sky = candidate & (selection_mask > 0)
        else:
            sky = self._connected_to_selection(candidate, selection_mask)

        # Remove isolated pinholes while retaining thin branches against the sky.
        sky_u8 = (sky.astype(np.uint8) * 255)
        sky_u8 = cv2.medianBlur(sky_u8, 3)
        feather = int(np.clip(options.feather, 0, 30))
        if feather > 0:
            sigma = max(0.65, feather * 0.72)
            soft_sky = cv2.GaussianBlur(
                sky_u8.astype(np.float32) / 255.0, (0, 0), sigmaX=sigma, sigmaY=sigma
            )
        else:
            soft_sky = sky_u8.astype(np.float32) / 255.0
        soft_sky = np.clip(soft_sky, 0.0, 1.0)
        alpha = np.round((1.0 - soft_sky) * 255.0).astype(np.uint8)

        info: dict[str, float | str] = {
            "removed_percent": float(np.mean(soft_sky) * 100.0),
            "backend": "离线 AI 模型" if used_ai else "智能颜色回退",
            "threshold": float(threshold),
        }
        return alpha, (soft_sky * 255.0).astype(np.uint8), info
