"""
Face embedding generation, L2-normalized centroid caching, and similarity scoring
for VisionAttend.

Uses DeepFace with `detector_backend="skip"` because face cropping is already
performed by MediaPipe in `face_detector.py`.
"""

import threading
from typing import Callable, Optional

import numpy as np
from deepface import DeepFace

from .config import MARGIN_RATIO

MODEL_NAME = "ArcFace"

DEFAULT_THRESHOLDS = {
    "Facenet": 0.40,
    "Facenet512": 0.30,
    "ArcFace": 0.68,
    "VGG-Face": 0.40,
}

_infer_lock = threading.RLock()


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of `vec`."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr.copy()
    return (arr / norm).astype(np.float32)


def get_embedding(face_crop_bgr: np.ndarray) -> np.ndarray:
    """
    Compute a 1D float32 face embedding vector from a pre-cropped BGR face image.
    """
    with _infer_lock:
        result = DeepFace.represent(
            img_path=face_crop_bgr,
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
        )
    return np.array(result[0]["embedding"], dtype=np.float32)


def warmup_embedder() -> np.ndarray:
    """Run one lightweight dummy ArcFace forward pass to pre-compile TF graphs."""
    dummy = np.zeros((112, 112, 3), dtype=np.uint8)
    return get_embedding(dummy)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine distance in [0, 2] between two embedding vectors."""
    a_norm = l2_normalize(a)
    b_norm = l2_normalize(b)
    return float(max(0.0, min(2.0, 1.0 - float(np.dot(a_norm, b_norm)))))


def get_threshold() -> float:
    """Return the default cosine-distance match threshold for `MODEL_NAME`."""
    return DEFAULT_THRESHOLDS.get(MODEL_NAME, 0.40)


def distance_to_confidence(distance: float, threshold: Optional[float] = None) -> float:
    """
    Convert a cosine distance into an intuitive confidence percentage in [0, 100].

    Matches at `distance == 0` map to 100%, `distance == threshold` maps to 65%,
    and distances above `threshold` decay smoothly to 0% at distance >= 1.30.
    """
    thresh = get_threshold() if threshold is None else max(float(threshold), 1e-4)
    dist = max(0.0, float(distance))
    if dist <= thresh:
        pct = 100.0 - (dist / thresh) * 35.0
    else:
        span = max(1.30 - thresh, 0.30)
        pct = 65.0 * max(0.0, 1.0 - (dist - thresh) / span)
    return round(max(0.0, min(100.0, pct)), 1)


class EmbeddingCache:
    """
    Thread-safe in-memory cache of L2-normalized pose embeddings and per-person
    centroids (`dict[person_id, {embeddings, centroid, ...}]`).
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._cache: dict[int, dict] = {}
        self._epoch: Optional[int] = None

    def invalidate(self) -> None:
        """Clear cached vectors so the next lookup reloads from storage."""
        with self._lock:
            self._cache = {}
            self._epoch = None

    def build_from_records(self, records: list, epoch: Optional[int] = None) -> dict[int, dict]:
        """
        Populate cache from `[(person_id, name, vector), ...]` or
        `[(person_id, name, member_code, department, vector), ...]`.
        """
        grouped: dict[int, dict] = {}
        for rec in records:
            if len(rec) == 3:
                person_id, name, vec = rec
                member_code, department = "", ""
            else:
                person_id, name, member_code, department, vec = rec

            normed = l2_normalize(vec)
            bucket = grouped.get(person_id)
            if bucket is None:
                bucket = {
                    "person_id": person_id,
                    "name": name,
                    "member_code": member_code or "",
                    "department": department or "",
                    "vectors": [],
                }
                grouped[person_id] = bucket
            bucket["vectors"].append(normed)

        compiled: dict[int, dict] = {}
        for person_id, bucket in grouped.items():
            mat = np.vstack(bucket["vectors"]).astype(np.float32)
            centroid = l2_normalize(np.mean(mat, axis=0))
            compiled[person_id] = {
                "person_id": person_id,
                "name": bucket["name"],
                "member_code": bucket["member_code"],
                "department": bucket["department"],
                "embeddings": mat,
                "centroid": centroid,
            }

        with self._lock:
            self._cache = compiled
            self._epoch = epoch
            return self._cache

    def get_or_load(
        self,
        loader_fn: Callable[[], list],
        current_epoch: Optional[int] = None,
    ) -> dict[int, dict]:
        """Return cached entries, reloading only if empty or `current_epoch` changed."""
        with self._lock:
            if self._cache and current_epoch is not None and self._epoch == current_epoch:
                return self._cache
            if self._epoch is not None and current_epoch is not None and self._epoch == current_epoch:
                return self._cache

        records = loader_fn()
        return self.build_from_records(records, epoch=current_epoch)

    def match(
        self,
        query_embedding: np.ndarray,
        threshold: Optional[float] = None,
        margin_ratio: float = MARGIN_RATIO,
    ) -> dict:
        """
        Compare `query_embedding` against every person's centroid and individual
        angle embeddings, taking `min(centroid_dist, min_pose_dist)` and enforcing
        runner-up margin rejection.
        """
        thresh = get_threshold() if threshold is None else float(threshold)
        q = l2_normalize(query_embedding)

        with self._lock:
            entries = list(self._cache.values())

        if not entries:
            return {
                "matched": False,
                "uncertain": False,
                "empty_roster": True,
                "ranked": [],
            }

        ranked = []
        for entry in entries:
            centroid_dist = max(0.0, float(1.0 - float(np.dot(q, entry["centroid"]))))
            pose_dists = 1.0 - (entry["embeddings"] @ q)
            min_pose_dist = max(0.0, float(np.min(pose_dists)))
            best_dist = min(centroid_dist, min_pose_dist)
            ranked.append(
                {
                    "person_id": entry["person_id"],
                    "name": entry["name"],
                    "member_code": entry["member_code"],
                    "department": entry["department"],
                    "distance": best_dist,
                    "centroid_distance": centroid_dist,
                    "pose_distance": min_pose_dist,
                }
            )

        ranked.sort(key=lambda r: r["distance"])
        best = ranked[0]
        dist = best["distance"]
        confidence_pct = distance_to_confidence(dist, thresh)

        if dist > thresh:
            return {
                "matched": False,
                "uncertain": False,
                "empty_roster": False,
                "person_id": None,
                "name": None,
                "member_code": "",
                "department": "",
                "distance": round(dist, 3),
                "confidence_pct": confidence_pct,
                "closest_name": best["name"],
                "ranked": ranked,
            }

        runner_up = ranked[1] if len(ranked) > 1 else None
        margin = (runner_up["distance"] - dist) if runner_up is not None else None
        min_margin = thresh * margin_ratio

        if runner_up is not None and margin < min_margin:
            return {
                "matched": False,
                "uncertain": True,
                "empty_roster": False,
                "person_id": None,
                "name": None,
                "member_code": "",
                "department": "",
                "candidates": [best["name"], runner_up["name"]],
                "distance": round(dist, 3),
                "confidence_pct": confidence_pct,
                "margin": round(float(margin), 3),
                "margin_needed": round(float(min_margin), 3),
                "ranked": ranked,
            }

        return {
            "matched": True,
            "uncertain": False,
            "empty_roster": False,
            "person_id": best["person_id"],
            "name": best["name"],
            "member_code": best["member_code"],
            "department": best["department"],
            "distance": round(dist, 3),
            "centroid_distance": round(best["centroid_distance"], 3),
            "pose_distance": round(best["pose_distance"], 3),
            "confidence_pct": confidence_pct,
            "margin": round(float(margin), 3) if margin is not None else None,
            "margin_needed": round(float(min_margin), 3),
            "ranked": ranked,
        }
