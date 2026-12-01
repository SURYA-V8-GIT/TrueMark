"""
Face embedding generation, vectorized NumPy centroid/pose matrix matching,
and similarity scoring for TrueMark.

Uses DeepFace with `detector_backend="skip"` because face cropping is already
performed by MediaPipe in `face_detector.py`, with automatic LAB CLAHE lighting
normalization for dim or harsh crops.
"""

import threading
from typing import Callable, Optional

import numpy as np
from deepface import DeepFace

from .config import (
    FAST_TRACK_MAX_DISTANCE,
    FAST_TRACK_MIN_MARGIN,
    MARGIN_RATIO,
    MIN_RUNNER_UP_MARGIN,
)
from .face_detector import normalize_lighting_clahe

MODEL_NAME = "ArcFace"

DEFAULT_THRESHOLDS = {
    "Facenet": 0.40,
    "Facenet512": 0.30,
    "ArcFace": 0.58,
    "VGG-Face": 0.40,
}

_infer_lock = threading.RLock()
_arcface_compiled = False


def _ensure_compiled_arcface() -> None:
    """
    Bind a compiled `@tf.function` forward pass onto DeepFace's cached ArcFace
    client so subsequent `DeepFace.represent(..., align=False)` calls avoid
    per-frame eager Keras Python dispatch overhead.
    """
    global _arcface_compiled
    if _arcface_compiled:
        return
    try:
        import tensorflow as tf
        from deepface.modules import modeling

        client = modeling.build_model(task="facial_recognition", model_name=MODEL_NAME)
        keras_model = getattr(client, "model", None)
        if keras_model is None:
            return
        orig_forward = client.forward

        @tf.function(
            input_signature=[tf.TensorSpec(shape=(1, 112, 112, 3), dtype=tf.float32)],
        )
        def _compiled_call(batch_tensor):
            return keras_model(batch_tensor, training=False)

        def _fast_forward(img):
            arr = np.asarray(img, dtype=np.float32)
            if arr.ndim == 3:
                arr = np.expand_dims(arr, axis=0)
            if arr.shape == (1, 112, 112, 3):
                return _compiled_call(arr).numpy()[0].tolist()
            return orig_forward(arr)

        client.forward = _fast_forward
        _arcface_compiled = True
    except Exception:
        # Defensive fallback: standard DeepFace eager forward still works.
        pass


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 copy of `vec`."""
    arr = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-8:
        return arr.copy()
    return (arr / norm).astype(np.float32)


def get_embedding(face_crop_bgr: np.ndarray, apply_clahe: bool = True) -> np.ndarray:
    """
    Compute an L2-normalized 1D float32 face embedding vector from an aligned
    face crop, applying gentle CLAHE normalization on dim/harsh crops before inference.
    """
    processed = face_crop_bgr
    if apply_clahe and face_crop_bgr is not None and face_crop_bgr.size > 0:
        processed, _, _ = normalize_lighting_clahe(face_crop_bgr)
    with _infer_lock:
        if not _arcface_compiled and type(DeepFace.represent).__name__ == "function":
            _ensure_compiled_arcface()
        result = DeepFace.represent(
            img_path=processed,
            model_name=MODEL_NAME,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
        )
    return l2_normalize(np.array(result[0]["embedding"], dtype=np.float32))


def warmup_embedder() -> np.ndarray:
    """Pre-compile and trace the ArcFace TensorFlow graph with a realistic dummy (112, 112, 3) uint8 crop."""
    with _infer_lock:
        _ensure_compiled_arcface()
    rng = np.random.default_rng(0)
    dummy = rng.integers(32, 224, size=(112, 112, 3), dtype=np.uint8)
    return get_embedding(dummy, apply_clahe=False)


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
    Thread-safe, epoch-invalidated in-memory cache storing all L2-normalized
    embeddings in a contiguous `(M, D)` float32 NumPy matrix alongside per-person
    centroids `(P, D)` for single-pass vectorized matching.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._load_lock = threading.Lock()
        self._cache: dict[int, dict] = {}
        self._people_meta: list[dict] = []
        self._matrix: Optional[np.ndarray] = None
        self._centroid_matrix: Optional[np.ndarray] = None
        self._row_person_idx: Optional[np.ndarray] = None
        self._epoch: Optional[int] = None

    def invalidate(self) -> None:
        """Clear cached vectors and contiguous matrices so next lookup reloads."""
        with self._lock:
            self._cache = {}
            self._people_meta = []
            self._matrix = None
            self._centroid_matrix = None
            self._row_person_idx = None
            self._epoch = None

    def build_from_records(self, records: list, epoch: Optional[int] = None) -> dict[int, dict]:
        """
        Populate cache and contiguous `(M, D)` / `(P, D)` matrices from
        `[(person_id, name, vector), ...]` or
        `[(person_id, name, roll_no, branch, vector), ...]`.
        """
        grouped: dict[int, dict] = {}
        for rec in records:
            if len(rec) == 3:
                person_id, name, vec = rec
                roll_no, branch = "", ""
            else:
                person_id, name, roll_no, branch, vec = rec

            normed = l2_normalize(vec)
            bucket = grouped.get(person_id)
            if bucket is None:
                bucket = {
                    "person_id": person_id,
                    "name": name,
                    "roll_no": roll_no or "",
                    "branch": branch or "",
                    "vectors": [],
                }
                grouped[person_id] = bucket
            bucket["vectors"].append(normed)

        compiled: dict[int, dict] = {}
        people_meta: list[dict] = []
        all_rows: list[np.ndarray] = []
        row_person_idx: list[int] = []
        centroid_rows: list[np.ndarray] = []

        for p_idx, (person_id, bucket) in enumerate(grouped.items()):
            mat = np.vstack(bucket["vectors"]).astype(np.float32)
            centroid = l2_normalize(np.mean(mat, axis=0))

            meta = {
                "person_id": person_id,
                "name": bucket["name"],
                "roll_no": bucket["roll_no"],
                "branch": bucket["branch"],
                "member_code": bucket["roll_no"],
                "department": bucket["branch"],
            }
            people_meta.append(meta)
            centroid_rows.append(centroid)
            for row in mat:
                all_rows.append(row)
                row_person_idx.append(p_idx)

            compiled[person_id] = {
                **meta,
                "embeddings": mat,
                "centroid": centroid,
            }

        if all_rows:
            matrix = np.ascontiguousarray(np.vstack(all_rows), dtype=np.float32)
            centroid_matrix = np.ascontiguousarray(np.vstack(centroid_rows), dtype=np.float32)
            idx_arr = np.asarray(row_person_idx, dtype=np.int64)
        else:
            matrix = None
            centroid_matrix = None
            idx_arr = None

        with self._lock:
            self._cache = compiled
            self._people_meta = people_meta
            self._matrix = matrix
            self._centroid_matrix = centroid_matrix
            self._row_person_idx = idx_arr
            self._epoch = epoch
            return self._cache

    def get_or_load(
        self,
        loader_fn: Callable[[], list],
        current_epoch: Optional[int] = None,
    ) -> dict[int, dict]:
        """Return cached entries, reloading only if empty or `current_epoch` changed."""
        with self._lock:
            if self._epoch is not None and current_epoch is not None and self._epoch == current_epoch:
                return self._cache

        with self._load_lock:
            with self._lock:
                if self._epoch is not None and current_epoch is not None and self._epoch == current_epoch:
                    return self._cache
            records = loader_fn()
            return self.build_from_records(records, epoch=current_epoch)

    def match(
        self,
        query_embedding: np.ndarray,
        threshold: Optional[float] = None,
        margin_ratio: float = MARGIN_RATIO,
        min_margin_abs: Optional[float] = MIN_RUNNER_UP_MARGIN,
    ) -> dict:
        """
        Compute cosine distances against all stored embeddings (`(M, D)`) and person
        centroids (`(P, D)`) via vectorized BLAS dot products (`1.0 - matrix @ q`).

        Requires BOTH best-pose distance AND centroid distance to pass strict
        ArcFace thresholds, and enforces a strict runner-up gap between the best
        and second-best student to prevent misidentification.
        """
        thresh = get_threshold() if threshold is None else float(threshold)
        pose_thresh = thresh
        centroid_thresh = thresh
        q = l2_normalize(query_embedding)

        with self._lock:
            matrix = self._matrix
            centroid_matrix = self._centroid_matrix
            row_idx = self._row_person_idx
            people_meta = self._people_meta

        num_people = len(people_meta)
        if matrix is None or centroid_matrix is None or row_idx is None or num_people == 0:
            return {
                "matched": False,
                "uncertain": False,
                "empty_roster": True,
                "fast_track": False,
                "ranked": [],
            }

        # Single vectorized matrix-vector dot products across all embeddings & centroids
        pose_dists = np.clip(1.0 - (matrix @ q), 0.0, 2.0)
        centroid_dists = np.clip(1.0 - (centroid_matrix @ q), 0.0, 2.0)

        min_pose_dists = np.full(num_people, 2.0, dtype=np.float32)
        np.minimum.at(min_pose_dists, row_idx, pose_dists)
        combined_dists = np.clip(0.60 * min_pose_dists + 0.40 * centroid_dists, 0.0, 2.0)

        if num_people > 5:
            cand_idx = np.argpartition(combined_dists, 5)[:5]
            order = cand_idx[np.argsort(combined_dists[cand_idx])]
        else:
            order = np.argsort(combined_dists)

        idx0 = int(order[0])
        dist = float(combined_dists[idx0])
        best_pose_dist = float(min_pose_dists[idx0])
        best_centroid_dist = float(centroid_dists[idx0])
        best_meta = people_meta[idx0]
        confidence_pct = distance_to_confidence(dist, thresh)

        ranked = [
            {
                "person_id": people_meta[int(i)]["person_id"],
                "name": people_meta[int(i)]["name"],
                "roll_no": people_meta[int(i)]["roll_no"],
                "branch": people_meta[int(i)]["branch"],
                "distance": float(combined_dists[int(i)]),
                "combined_distance": float(combined_dists[int(i)]),
                "centroid_distance": float(centroid_dists[int(i)]),
                "pose_distance": float(min_pose_dists[int(i)]),
            }
            for i in order[:5]
        ]

        passes_thresholds = (
            best_pose_dist <= pose_thresh
            and best_centroid_dist <= centroid_thresh
            and dist <= thresh
        )
        if not passes_thresholds:
            return {
                "matched": False,
                "uncertain": False,
                "empty_roster": False,
                "fast_track": False,
                "person_id": None,
                "distance": round(dist, 3),
                "combined_distance": round(dist, 3),
                "pose_distance": round(best_pose_dist, 3),
                "centroid_distance": round(best_centroid_dist, 3),
                "confidence_pct": confidence_pct,
                "ranked": ranked,
            }

        margin = float(combined_dists[int(order[1])] - dist) if len(order) > 1 else None
        abs_floor = 0.0 if min_margin_abs is None else float(min_margin_abs)
        min_margin = max(abs_floor, thresh * float(margin_ratio))

        if margin is not None and margin < min_margin:
            return {
                "matched": False,
                "uncertain": True,
                "empty_roster": False,
                "fast_track": False,
                "person_id": None,
                "distance": round(dist, 3),
                "combined_distance": round(dist, 3),
                "pose_distance": round(best_pose_dist, 3),
                "centroid_distance": round(best_centroid_dist, 3),
                "confidence_pct": confidence_pct,
                "margin": round(margin, 3),
                "margin_needed": round(float(min_margin), 3),
                "ranked": ranked,
            }

        fast_track = (dist <= FAST_TRACK_MAX_DISTANCE) and (
            margin is None or margin >= FAST_TRACK_MIN_MARGIN
        )

        return {
            "matched": True,
            "uncertain": False,
            "empty_roster": False,
            "fast_track": fast_track,
            "person_id": best_meta["person_id"],
            "name": best_meta["name"],
            "roll_no": best_meta["roll_no"],
            "branch": best_meta["branch"],
            "member_code": best_meta["member_code"],
            "department": best_meta["department"],
            "distance": round(dist, 3),
            "combined_distance": round(dist, 3),
            "centroid_distance": round(best_centroid_dist, 3),
            "pose_distance": round(best_pose_dist, 3),
            "confidence_pct": confidence_pct,
            "margin": round(margin, 3) if margin is not None else None,
            "margin_needed": round(float(min_margin), 3),
            "ranked": ranked,
        }
