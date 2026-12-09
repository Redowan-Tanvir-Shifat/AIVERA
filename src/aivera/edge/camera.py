"""Singleton Camera Manager (Invariant 2): exclusive RAM-only webcam 0 frame bus."""

import threading
import time
from typing import Any

import cv2
import numpy as np


class SingletonCameraBus:
    """Owns Windows webcam 0 exclusively, serving RAM-only frames with zero disk writes."""

    def __init__(self, camera_index: int = 0) -> None:
        self.camera_index = camera_index
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._last_frame: np.ndarray | None = None
        self._last_capture_ts: float = 0.0

    def _ensure_open(self) -> cv2.VideoCapture | None:
        if self._cap is not None and self._cap.isOpened():
            return self._cap
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            self._cap = None
            return None
        # Single initial warmup read
        cap.read()
        self._cap = cap
        return self._cap

    def capture_frame(self, max_age_s: float = 0.5) -> np.ndarray | None:
        """Return a fresh BGR frame in RAM (<40 ms when camera is warm)."""
        with self._lock:
            now = time.monotonic()
            if self._last_frame is not None and (now - self._last_capture_ts) <= max_age_s:
                return self._last_frame.copy()

            cap = self._ensure_open()
            if cap is None:
                return None

            ok, frame = cap.read()
            if ok and frame is not None:
                self._last_frame = frame.copy()
                self._last_capture_ts = time.monotonic()
                return frame
            # Re-open once if camera handle went stale
            self.release()
            return None

    def release(self) -> None:
        """Release the exclusive webcam handle cleanly."""
        if self._cap is not None:
            try:
                self._cap.release()
            finally:
                self._cap = None

    @staticmethod
    def mean_brightness(frame_bgr: np.ndarray) -> float:
        """Compute average luminance (0-255) to detect pitch-dark rooms."""
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        return float(np.mean(gray))

