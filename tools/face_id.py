"""Measured face identity: is the face in a frame the same person as on the character sheet?

Uses the two small face models that ship for OpenCV (YuNet finds faces, SFace turns a face into
numbers). It runs on this PC's processor in a few milliseconds per frame and needs no GPU. A score
is the cosine similarity between a face in the frame and the face on the character sheet.

Measured on this project's own pictures (2026-12-03): two character sheets of the same character
scored 0.41-0.67 and sheets of different characters 0.19-0.31, so on large faces a limit near 0.3
separates them. On the small faces of wide shots (60-120 pixels) the right person scored anywhere
from 0.1 to 0.8, which is noise. So every score comes with the face's size, and the pipeline only
lets faces above a minimum size decide; smaller ones are recorded for the scorecard.

The model files are not part of the repository. Download them once with:
    .venv\\Scripts\\python.exe main_film.py --get-face-models
"""
from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

MODEL_FILES = {
    "face_detection_yunet_2023mar.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx":
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}


def download_models(folder: str) -> None:
    import urllib.request

    os.makedirs(folder, exist_ok=True)
    for name, url in MODEL_FILES.items():
        path = os.path.join(folder, name)
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            print(f"already there: {path}")
            continue
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
        print(f"saved {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


class FaceID:
    def __init__(self, folder: str = "models/face", min_face: int = 40, detect_score: float = 0.6):
        self.folder = folder
        self.min_face = int(min_face)
        self.detect_score = float(detect_score)
        self._detector = None
        self._recogniser = None
        det, rec = (os.path.join(folder, n) for n in MODEL_FILES)
        self.available = os.path.exists(det) and os.path.exists(rec)
        if self.available:
            try:
                self._detector = cv2.FaceDetectorYN.create(det, "", (320, 320), self.detect_score, 0.3, 50)
                self._recogniser = cv2.FaceRecognizerSF.create(rec, "")
            except Exception as exc:  # a broken download must not stop a render
                logger.warning("Face models could not be loaded (%s); the face score is off", exc)
                self.available = False

    def faces(self, frame) -> List[Tuple[Tuple[int, int, int, int], np.ndarray]]:
        """(box, embedding) for every face large enough to judge."""
        if not self.available:
            return []
        h, w = frame.shape[:2]
        self._detector.setInputSize((w, h))
        _, found = self._detector.detect(frame)
        out = []
        for face in (found if found is not None else []):
            x, y, fw, fh = (int(v) for v in face[:4])
            if min(fw, fh) < self.min_face:
                continue
            feature = self._recogniser.feature(self._recogniser.alignCrop(frame, face)).flatten().astype("float32")
            norm = float(np.linalg.norm(feature))
            if norm > 0:
                out.append(((x, y, fw, fh), feature / norm))
        return out

    def reference(self, image_path: str) -> Optional[np.ndarray]:
        """The embedding of the largest face on a character sheet."""
        frame = cv2.imread(image_path)
        if frame is None:
            return None
        found = self.faces(frame)
        if not found:
            return None
        return max(found, key=lambda f: f[0][2] * f[0][3])[1]

    def scores(self, frame, references: Dict[str, np.ndarray]) -> Dict[str, Optional[Tuple[float, int]]]:
        """For each named person, (similarity, face size in pixels) of the face in the frame that fits them best.
        Each face is given to one person only. None means no face of that person was found."""
        result: Dict[str, Optional[Tuple[float, int]]] = {name: None for name in references}
        found = self.faces(frame)
        if not found or not references:
            return result
        names = list(references)
        table = np.array([[float(np.dot(references[n], emb)) for _, emb in found] for n in names])
        for _ in range(min(len(names), len(found))):
            i, j = np.unravel_index(int(np.argmax(table)), table.shape)
            if table[i, j] == -np.inf:
                break
            result[names[i]] = (float(table[i, j]), int(min(found[j][0][2], found[j][0][3])))
            table[i, :] = -np.inf
            table[:, j] = -np.inf
        return result
