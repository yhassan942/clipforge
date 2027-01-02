"""Finds the streamer's facecam so the vertical layout can put the face on top.

Faces come from YuNet, a small model (230 KB, MIT license) that ships in
`clipforge/models` and runs on the CPU, leaving the GPU's memory for
transcription. Unlike the older Haar detector it also sees tilted, side-on and
badly lit faces.

A face alone does not say where the webcam picture ends, so `cam_box` looks for
the straight edges around it that stay put while everything else moves. Only
the final cut is sampled. When the answer is not clear the result is "none",
and the clip shows the whole screen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..util.log import get_logger

log = get_logger("render.facecam")

Face = tuple[float, float, float, float]        # x, y, w, h as fractions of the frame
MODEL = Path(__file__).resolve().parent.parent / "models" / "face_detection_yunet_2023mar.onnx"
LOOK_W, LOOK_H = 640, 360       # faces and edges are searched at this size
MIN_FACE_SCORE = 0.6
SEEN = 0.5                      # a webcam face must be there in this share of the frames
FULLCAM_SEEN = 0.7              # a full camera too: if the stream switches scenes, nothing may be cropped
EDGE_STEP = 10                  # gray levels between neighbours that count as an edge
ALIVE = 1.0                     # gray levels a face changes by between samples; a poster stays near 0
MIN_EDGE = 0.55                 # how unbroken and constant the webcam's border must be
MAYBE_EDGE = 0.45               # from here on it may be a webcam: too unsure to use, too likely to crop off
MIN_EDGE_FREE = 0.85           # the same for a box away from every side of the screen: it may be a door or a window


@dataclass
class FaceResult:
    """Where the streamer's face is, and whether the camera is a small box or the whole screen."""

    kind: str                                   # "box" | "fullcam" | "none"
    box: tuple[float, float, float, float] | None = None   # x, y, w, h as fractions of the frame
    face_cx: float = 0.5                        # face center x (fraction), for FULLCAM
    face: Face | None = None                    # the streamer's face, where it usually is
    reach: Face | None = None                   # the area his face moves in, for the webcam crop
    spread: float = 0.0                         # width that holds every main face (fraction), for FULLCAM
    faces: list[list[Face]] = field(default_factory=list, repr=False)     # every face, per sampled frame


def sample_frames(video: Path, start: float = 0.0, end: float | None = None, count: int = 16) -> list[np.ndarray]:
    """Color frames spread evenly over [start, end]."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    end = min(end, total) if end else total
    frames = []
    for t in np.linspace(start, max(start, end - 0.2), count):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def find_faces(frames: list[np.ndarray], min_score: float = MIN_FACE_SCORE) -> list[list[Face]]:
    """Every face in every frame."""
    import cv2

    out: list[list[Face]] = []
    detector, size = None, None
    for frame in frames:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (LOOK_W, max(2, round(h * LOOK_W / w))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        if detector is None or size != (sw, sh):
            size = (sw, sh)
            detector = cv2.FaceDetectorYN.create(str(MODEL), "", size, min_score)
        _, found = detector.detect(small)
        out.append([(float(f[0]) / sw, float(f[1]) / sh, float(f[2]) / sw, float(f[3]) / sh)
                    for f in (found if found is not None else [])])
    return out


def _center(f: Face) -> tuple[float, float]:
    """The middle of a face."""
    return f[0] + f[2] / 2, f[1] + f[3] / 2


def _median(faces: list[Face]) -> Face:
    """The usual place of a face that moves around."""
    return tuple(float(v) for v in np.median(np.array(faces), axis=0))


def steady_faces(faces: list[list[Face]], share: float = SEEN, reach: float = 0.09) -> list[Face]:
    """Faces that keep showing up in one spot, the most constant first."""
    spots: list[list[tuple[int, Face]]] = []
    for i, frame in enumerate(faces):
        for f in frame:
            cx, cy = _center(f)
            for spot in spots:
                mx, my = _center(_median([g for _, g in spot]))
                if abs(cx - mx) < reach and abs(cy - my) < reach * 1.4:
                    spot.append((i, f))
                    break
            else:
                spots.append([(i, f)])
    seen = [(len({i for i, _ in s}), _median([f for _, f in s])) for s in spots]
    return [f for n, f in sorted(seen, key=lambda s: -s[0]) if n >= max(3, share * len(faces))]


def cam_box(gray: np.ndarray, face: Face) -> tuple[Face, float] | None:
    """The rectangle of fixed straight edges around `face`, and how sure (0 to 1).
    gray: (n, h, w). The side of the screen counts as an edge, but at least two
    real edges are needed."""
    n, h, w = gray.shape
    f = gray.astype(np.float32)
    # Share of frames with an edge at each spot: a border is there in all of them.
    vert = (np.abs(np.diff(f, axis=2)) > EDGE_STEP).mean(axis=0)          # (h, w-1): edge between x and x+1
    hori = (np.abs(np.diff(f, axis=1)) > EDGE_STEP).mean(axis=0)          # (h-1, w)
    # Scaling can smear a border over two pixels.
    vert = np.maximum(vert, np.pad(vert, ((0, 0), (1, 0)))[:, :-1])
    hori = np.maximum(hori, np.pad(hori, ((1, 0), (0, 0)))[:-1])
    vsum = np.pad(np.cumsum(vert, axis=0), ((1, 0), (0, 0)))
    hsum = np.pad(np.cumsum(hori, axis=1), ((0, 0), (1, 0)))
    fx, fy, fw, fh = face[0] * w, face[1] * h, face[2] * w, face[3] * h

    def best(lines: np.ndarray, offset: int, k: int = 14) -> list[int]:
        """The strongest lines, one per border: neighbours within 3 pixels are the same one."""
        found: list[int] = []
        for i in np.argsort(-lines):
            if all(abs(int(i) + offset - j) > 3 for j in found):
                found.append(int(i) + offset)
                if len(found) == k:
                    break
        return found

    y0, y1 = int(max(0, fy)), int(min(h, fy + fh))
    x0, x1 = int(max(0, fx)), int(min(w, fx + fw))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    beside, above = vsum[y1] - vsum[y0], hsum[:, x1] - hsum[:, x0]
    left = [0] + best(beside[:max(0, x0 - 2)], 1)
    right = [w] + best(beside[min(w - 1, x1 + 2):], min(w - 1, x1 + 2) + 1)
    top = [0] + best(above[:max(0, y0 - 1)], 1)
    bottom = [h] + best(above[min(h - 1, y1 + 1):], min(h - 1, y1 + 1) + 1)

    l, r, t, b = (g.ravel() for g in np.meshgrid(left, right, top, bottom, indexing="ij"))
    bw, bh = r - l, b - t
    ok = ((bw >= 0.08 * w) & (bw <= 0.5 * w) & (bh >= 0.1 * h) & (bh <= 0.6 * h)
          & (bw >= 0.75 * bh) & (bw <= 2.6 * bh) & (fh >= 0.22 * bh) & (fh <= 0.85 * bh))
    l, r, t, b, bw, bh = (g[ok] for g in (l, r, t, b, bw, bh))
    if not len(l):
        return None
    nan = np.nan
    sides = np.stack([                      # how unbroken and constant each side is; the screen's own edge is no evidence
        np.where(l > 0, (vsum[b, l - 1] - vsum[t, l - 1]) / bh, nan),
        np.where(r < w, (vsum[b, np.minimum(r, w - 1) - 1] - vsum[t, np.minimum(r, w - 1) - 1]) / bh, nan),
        np.where(t > 0, (hsum[t - 1, r] - hsum[t - 1, l]) / bw, nan),
        np.where(b < h, (hsum[np.minimum(b, h - 1) - 1, r] - hsum[np.minimum(b, h - 1) - 1, l]) / bw, nan)])
    real = (~np.isnan(sides)).sum(axis=0)
    # The weakest side decides. A webcam usually sits against the screen's edge.
    score = np.where(real >= 2, 0.6 * np.nanmin(sides, axis=0) + 0.4 * np.nanmean(sides, axis=0) + 0.04 * (4 - real), 0)
    # Lines inside the webcam (a flagpole, a shelf) can look like a border too:
    # most webcams are 16:9, and of two good boxes the larger one is the webcam.
    shape = score + 0.12 * np.maximum(0, 1 - np.abs(bw / bh - 16 / 9) / 0.6)
    near = np.flatnonzero((shape >= shape.max() - 0.07) & (score >= min(MIN_EDGE, score[shape.argmax()])))
    i = near[np.argmax((bw * bh)[near] * np.where(shape[near] >= shape.max() - 0.05, 1.3, 1.0))]
    return (float(l[i] / w), float(t[i] / h), float(bw[i] / w), float(bh[i] / h)), float(score[i])


def alive(gray: np.ndarray, face: Face) -> bool:
    """False for a poster or a paused video: a real face moves."""
    _, h, w = gray.shape
    x, y, fw, fh = face
    f = gray[:, int(max(0, y) * h): int((y + fh) * h) + 1, int(max(0, x) * w): int((x + fw) * w) + 1].astype(np.float32)
    return len(f) > 1 and float(np.median(np.abs(np.diff(f, axis=0)).mean(axis=(1, 2)))) > ALIVE


def main_faces(frame: list[Face]) -> list[Face]:
    """The people a frame is about: no posters, figures or passers-by."""
    largest = max((f[3] for f in frame), default=0.0)
    return [f for f in frame if f[3] >= max(0.1, 0.45 * largest)]


def classify_faces(faces: list[list[Face]], gray: np.ndarray) -> FaceResult:
    """A webcam box, a camera that fills the screen, or not sure ("none")."""
    n = len(faces)
    if n < 4:
        return FaceResult("none", faces=faces)
    steady = steady_faces(faces)
    boxes = [(found[1], found[0], f) for f in steady[:8]
             if alive(gray, f) and (found := cam_box(gray, f)) and found[1] >= MAYBE_EDGE]
    def touching(box: Face) -> int:
        """How many edges of the screen a box touches. Webcams usually sit in a corner."""
        x, y, w, h = box
        return (x < 0.02) + (y < 0.02) + (x + w > 0.98) + (y + h > 0.98)
    maybe = any(touching(b[1]) for b in boxes)
    boxes = [b for b in boxes if b[0] >= (MIN_EDGE if touching(b[1]) else MIN_EDGE_FREE)]
    if boxes:
        # A person in a video being watched can sit in a box too, so a box
        # against the edge of the screen goes first.
        _, box, face = max(boxes, key=lambda b: b[0] + 0.25 * min(2, touching(b[1])))
        mine = [f for frame in faces for f in frame if box[0] <= _center(f)[0] <= box[0] + box[2]
                and box[1] <= _center(f)[1] <= box[1] + box[3] and f[3] > 0.6 * face[3]]
        x0, y0 = (float(np.percentile([f[i] for f in mine], 15)) for i in (0, 1))
        x1, y1 = (float(np.percentile([f[i] + f[i + 2] for f in mine], 85)) for i in (0, 1))
        return FaceResult("box", box=box, face_cx=_center(face)[0], face=face, reach=(x0, y0, x1 - x0, y1 - y0),
                          faces=faces)

    shown = [m for frame in faces if (m := main_faces(frame))]
    if maybe or len(shown) < FULLCAM_SEEN * n:
        return FaceResult("none", faces=faces)
    face = _median([max(frame, key=lambda f: f[3]) for frame in shown])
    lo = float(np.percentile([min(f[0] for f in frame) for frame in shown], 10))
    hi = float(np.percentile([max(f[0] + f[2] for f in frame) for frame in shown], 90))
    # One face near the side of the screen is a webcam whose border was not found.
    alone = hi - lo < 2.5 * face[2]
    if face[3] < 0.15 or (alone and not 0.2 < _center(face)[0] < 0.8):
        return FaceResult("none", faces=faces)
    return FaceResult("fullcam", face_cx=(lo + hi) / 2, face=face, spread=hi - lo, faces=faces)


def detect_facecam(video: Path, start: float = 0.0, end: float | None = None) -> FaceResult:
    """Find the webcam in a stretch of video. "none" when anything goes wrong, so a clip never fails on it."""
    try:
        import cv2

        frames = sample_frames(video, start, end)
        gray = [cv2.cvtColor(cv2.resize(f, (LOOK_W, LOOK_H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                for f in frames]
        return classify_faces(find_faces(frames), np.array(gray))
    except Exception as exc:
        log.warning("face detection failed: %s", exc)
        return FaceResult("none")
