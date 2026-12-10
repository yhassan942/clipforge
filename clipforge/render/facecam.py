"""Finds the streamer's facecam so the vertical layout can put the face on top.

Uses OpenCV's bundled Haar face detector: it needs no model download and runs
on the CPU, leaving the GPU's memory for transcription. It is less accurate
than MediaPipe, so the result is a vote over many frames, not a single frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..util.log import get_logger

log = get_logger("facecam")


@dataclass
class FaceResult:
    kind: str                                   # "box" | "fullcam" | "none"
    box: tuple[float, float, float, float] | None = None   # x, y, w, h as fractions of the frame
    face_cx: float = 0.5                        # face center x (fraction), for FULLCAM


def _sample_frames(video: Path, count: int = 16) -> list[np.ndarray]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    if total > 0:
        for idx in np.linspace(0, max(total - 1, 0), count).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
    cap.release()
    return frames


def classify_faces(faces: list[tuple[float, float, float, float]], n_frames: int) -> FaceResult:
    """Decide the layout from face boxes (fractions of the frame) seen across frames.

    - A face that is big or near the middle means the camera fills the screen.
    - Small faces that keep showing up in one spot mean a corner facecam.
    """
    if n_frames == 0 or len(faces) < max(3, n_frames // 4):
        return FaceResult("none")
    arr = np.array(faces)
    cx, cy = arr[:, 0] + arr[:, 2] / 2, arr[:, 1] + arr[:, 3] / 2
    med_w, med_h = float(np.median(arr[:, 2])), float(np.median(arr[:, 3]))
    med_cx, med_cy = float(np.median(cx)), float(np.median(cy))

    if med_h > 0.28 or (med_h > 0.16 and 0.3 < med_cx < 0.7 and 0.2 < med_cy < 0.7):
        return FaceResult("fullcam", face_cx=med_cx)

    # Corner facecam: faces cluster tightly. Grow the face box into a webcam-sized box.
    if float(np.std(cx)) < 0.08 and float(np.std(cy)) < 0.08:
        w = min(0.45, med_w * 3.2)
        h = min(0.50, med_h * 3.0)
        x = float(np.clip(med_cx - w / 2, 0, 1 - w))
        y = float(np.clip(med_cy - h * 0.45, 0, 1 - h))
        return FaceResult("box", box=(x, y, w, h), face_cx=med_cx)
    return FaceResult("none")


def detect_facecam(video: Path) -> FaceResult:
    try:
        import cv2

        cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        frames = _sample_frames(video)
        faces: list[tuple[float, float, float, float]] = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            found = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=6,
                                             minSize=(width // 30, width // 30))
            if len(found):
                # Keep the largest face per frame.
                x, y, w, h = max(found, key=lambda f: f[2] * f[3])
                faces.append((x / width, y / height, w / width, h / height))
        return classify_faces(faces, len(frames))
    except Exception as exc:
        log.warning("face detection failed: %s", exc)
        return FaceResult("none")
