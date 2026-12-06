"""Read the newest webcam frame and track one hand with a pretrained model."""

import os
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
from sys import platform
from threading import Condition, Event, Lock, Thread
from time import monotonic

from .paths import MODEL_PATH, PROJECT_DIR

# MediaPipe imports Matplotlib's drawing utilities. Keep their cache here.
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".cache" / "matplotlib"))

import cv2
import mediapipe as mp
import numpy as np


@dataclass(frozen=True)
class Frame:
    timestamp: float
    preview_rgb: np.ndarray | None = None
    points: list[tuple[float, float]] | None = None
    status: str = "Opening camera..."


def request_macos_camera_access() -> Future[bool]:
    """Request camera permission on the UI thread before opening a capture device."""
    from AVFoundation import (
        AVCaptureDevice, AVAuthorizationStatusAuthorized,
        AVAuthorizationStatusNotDetermined, AVMediaTypeVideo,
    )

    permission: Future[bool] = Future()
    status = AVCaptureDevice.authorizationStatusForMediaType_(AVMediaTypeVideo)
    if status == AVAuthorizationStatusNotDetermined:
        AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVMediaTypeVideo, lambda granted: permission.set_result(bool(granted)),
        )
    else:
        permission.set_result(status == AVAuthorizationStatusAuthorized)
    return permission


class HandCamera:
    def __init__(self, index: int = 0):
        self.index = index
        self._latest = Frame(0)
        self._output_lock = Lock()
        self._input = Condition()
        self._raw_frame: tuple[float, np.ndarray] | None = None
        self._capture_error: str | None = None
        self._stop = Event()
        self._permission = request_macos_camera_access() if platform == "darwin" else None
        if self._permission is not None and not self._permission.done():
            self._latest = Frame(0, status="Allow camera access in macOS.")
        self._capture_thread = Thread(target=self._capture, name="webcam-capture", daemon=True)
        self._inference_thread = Thread(target=self._infer, name="hand-inference", daemon=True)
        self._inference_thread.start()
        self._capture_thread.start()

    def latest(self) -> Frame:
        with self._output_lock:
            return self._latest

    def _publish(self, frame: Frame) -> None:
        with self._output_lock:
            self._latest = frame

    def _capture_failed(self, reason: str) -> None:
        with self._input:
            self._capture_error = reason
            self._input.notify()

    def _capture(self) -> None:
        try:
            if self._permission is not None and not self._wait_for_permission(self._permission):
                if not self._stop.is_set():
                    self._capture_failed("Enable Camera in macOS Settings.")
                return
            self._capture_with_fallback()
        except Exception as error:
            print(f"Camera capture error: {error}", flush=True)
            self._capture_failed("Camera failed. Check the device.")

    def _wait_for_permission(self, permission: Future[bool]) -> bool:
        while not self._stop.is_set():
            try:
                return permission.result(timeout=0.1)
            except TimeoutError:
                continue
        return False

    def _capture_with_fallback(self) -> None:
        if platform == "darwin":
            backends = (cv2.CAP_AVFOUNDATION,)
        elif platform == "win32":
            backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY)
        else:
            backends = (cv2.CAP_ANY,)
        for backend in backends:
            if self._stop.is_set():
                return
            camera = cv2.VideoCapture(self.index, backend)
            try:
                if not camera.isOpened():
                    continue
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                camera.set(cv2.CAP_PROP_FPS, 30)
                if platform != "darwin":
                    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if self._read_frames(camera):
                    return
            finally:
                camera.release()
        self._capture_failed("Camera unavailable. Check the device.")

    def _read_frames(self, camera: cv2.VideoCapture) -> bool:
        failures = 0
        received = False
        while not self._stop.is_set():
            success, bgr = camera.read()
            if not success:
                failures += 1
                if failures >= (20 if received else 4):
                    return False
                self._stop.wait(0.04)
                continue
            received = True
            failures = 0
            timestamp = monotonic()
            with self._input:
                # Overwrite, rather than queue, frames that arrive during inference.
                self._raw_frame = (timestamp, bgr)
                self._input.notify()
        return True

    def _wait_for_frame(self, last_timestamp: float) -> tuple[float, np.ndarray] | None:
        with self._input:
            self._input.wait_for(
                lambda: self._stop.is_set()
                or self._capture_error is not None
                or (self._raw_frame is not None and self._raw_frame[0] > last_timestamp)
            )
            if self._stop.is_set() or self._capture_error is not None:
                return None
            return self._raw_frame

    def _infer(self) -> None:
        try:
            if not MODEL_PATH.is_file():
                installer = "Play.command" if platform == "darwin" else "Install.cmd"
                self._publish(Frame(monotonic(), status=f"Model missing. Run {installer}."))
                return
            detector = mp.tasks.vision
            options = detector.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
                running_mode=detector.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.50,
                min_hand_presence_confidence=0.48,
                min_tracking_confidence=0.50,
            )
            with detector.HandLandmarker.create_from_options(options) as landmarker:
                self._track_frames(landmarker)
            if self._capture_error:
                self._publish(Frame(monotonic(), status=self._capture_error))
        except Exception as error:
            print(f"Camera or hand model error: {error}", flush=True)
            self._publish(Frame(monotonic(), status="Tracking failed. Restart the game."))
        finally:
            self._stop.set()

    def _track_frames(self, landmarker) -> None:
        timestamp = 0.0
        last_ms = -1
        next_infer = 0.0
        min_interval = 1.0 / 35.0
        while True:
            raw_frame = self._wait_for_frame(timestamp)
            if raw_frame is None:
                return
            timestamp, bgr = raw_frame
            now = monotonic()
            if now < next_infer:
                self._stop.wait(next_infer - now)
                if self._stop.is_set():
                    return
                with self._input:
                    if self._raw_frame is not None and self._raw_frame[0] > timestamp:
                        raw_frame = self._raw_frame
                timestamp, bgr = raw_frame
            next_infer = monotonic() + min_interval
            last_ms = max(last_ms + 1, int(timestamp * 1000))
            prepared = prepare_frame(bgr)
            result = landmarker.detect_for_video(to_mp_image(prepared), last_ms)
            preview = cv2.resize(prepared, (224, 168), interpolation=cv2.INTER_LINEAR)
            landmarks = result.hand_landmarks
            points = [(point.x, point.y) for point in landmarks[0]] if landmarks else []
            self._publish(Frame(timestamp, preview, points, "Tracking hand" if points else "Show one hand to the camera"))

    def close(self) -> None:
        self._stop.set()
        with self._input:
            self._input.notify_all()
        self._capture_thread.join(timeout=1.2)
        self._inference_thread.join(timeout=0.6)


def prepare_frame(bgr: np.ndarray) -> np.ndarray:
    bgr = cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(cv2.flip(bgr, 1), cv2.COLOR_BGR2RGB)


def to_mp_image(rgb: np.ndarray) -> mp.Image:
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
