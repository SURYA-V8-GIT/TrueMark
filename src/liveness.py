"""
Real-time anti-spoofing (liveness detection) and spatial face-track cache for TrueMark.

Combines MediaPipe FaceLandmarker Eye Aspect Ratio (EAR) blink detection with
short-window head-pose micro-movement variance checks so static photos or
screen replays fail verification when strict anti-spoofing is enabled.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import random
import threading
import time
from typing import Optional, Sequence

import numpy as np

from .config import (
    EAR_BLINK_HIGH,
    EAR_BLINK_LOW,
    EAR_BLINK_MAX_FRAMES,
    EAR_BLINK_MIN_FRAMES,
    HEAD_TURN_CHALLENGE_MIN_DEG,
    LEFT_EYE_LANDMARKS,
    LIVENESS_MIN_EAR_STD,
    LIVENESS_MIN_POSE_STD,
    LIVENESS_POSE_WINDOW,
    LIVENESS_VERIFICATION_TTL_SECONDS,
    MAX_TRACKED_SESSIONS,
    MAX_TRACKS_PER_SESSION,
    RECOGNITION_HISTORY_LEN,
    RIGHT_EYE_LANDMARKS,
    SESSION_TRACK_TTL_SECONDS,
    SPOOF_LOG_COOLDOWN_SECONDS,
    TRACK_TIMEOUT_SECONDS,
    VERIFIED_REEMBED_COOLDOWN_SECONDS,
)


def _landmark_xy(landmark, width: int, height: int) -> tuple[float, float]:
    """Extract pixel (x, y) coordinates from a MediaPipe landmark or tuple."""
    if hasattr(landmark, "x") and hasattr(landmark, "y"):
        return float(landmark.x) * width, float(landmark.y) * height
    return float(landmark[0]) * width, float(landmark[1]) * height


def bbox_iou(
    box_a: tuple[int, int, int, int],
    box_b: tuple[int, int, int, int],
) -> float:
    """Compute Intersection over Union (IoU) between two `(x1, y1, x2, y2)` boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def compute_eye_aspect_ratio(points: Sequence[Sequence[float]]) -> float:
    """
    Compute the 6-point Eye Aspect Ratio:
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2.0 * ||p1 - p4||)
    """
    if len(points) != 6:
        raise ValueError(f"Expected 6 eye landmarks, got {len(points)}")
    pts = np.asarray(points, dtype=np.float64)
    vertical_1 = float(np.linalg.norm(pts[1] - pts[5]))
    vertical_2 = float(np.linalg.norm(pts[2] - pts[4]))
    horizontal = float(np.linalg.norm(pts[0] - pts[3]))
    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def extract_ears_from_landmarks(
    landmarks,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float]:
    """
    Compute (avg_ear, left_ear, right_ear) from a 478-point MediaPipe face mesh.
    """
    left_pts = [
        _landmark_xy(landmarks[idx], frame_width, frame_height)
        for idx in LEFT_EYE_LANDMARKS
    ]
    right_pts = [
        _landmark_xy(landmarks[idx], frame_width, frame_height)
        for idx in RIGHT_EYE_LANDMARKS
    ]
    left_ear = compute_eye_aspect_ratio(left_pts)
    right_ear = compute_eye_aspect_ratio(right_pts)
    avg_ear = (left_ear + right_ear) / 2.0
    return avg_ear, left_ear, right_ear


@dataclass
class LivenessStatus:
    """Snapshot of a tracked face's liveness and temporal telemetry."""

    track_id: int
    ear: Optional[float]
    blink_detected: bool
    blink_count: int
    pose_variance: float
    pose_std: float
    is_static: bool
    liveness_verified: bool
    status: str
    challenge_type: str = "blink"
    challenge_prompt: str = "Verifying... Blink to confirm"
    yaw_delta: float = 0.0
    turn_detected: bool = False


@dataclass
class _FaceTrack:
    track_id: int
    bbox: tuple[int, int, int, int]
    center: tuple[float, float]
    last_seen_ts: float
    challenge_type: str = "blink"
    ear_history: deque = field(default_factory=lambda: deque(maxlen=16))
    pose_history: deque = field(default_factory=lambda: deque(maxlen=LIVENESS_POSE_WINDOW))
    candidate_history: deque = field(default_factory=lambda: deque(maxlen=RECOGNITION_HISTORY_LEN))
    closed_frames: int = 0
    transitional_frames: int = 0
    awaiting_recovery: bool = False
    blink_count: int = 0
    last_blink_ts: Optional[float] = None
    initial_yaw: Optional[float] = None
    max_yaw_delta: float = 0.0
    last_turn_ts: Optional[float] = None
    last_person_id: Optional[int] = None
    verified_until_ts: Optional[float] = None
    verified_person_id: Optional[int] = None
    verified_person_meta: Optional[dict] = None
    verified_scan_result: Optional[dict] = None
    last_spoof_log_ts: Optional[float] = None


class LivenessVerifier:
    """
    Maintains per-session rolling EAR blink state, randomized head-turn/blink
    anti-replay challenges, short-window pose variance, per-track confirmation
    queues, and short post-verification ArcFace skip cooldowns.
    """

    def __init__(
        self,
        ear_low: float = EAR_BLINK_LOW,
        ear_high: float = EAR_BLINK_HIGH,
        blink_min_frames: int = EAR_BLINK_MIN_FRAMES,
        blink_max_frames: int = EAR_BLINK_MAX_FRAMES,
        min_pose_std: float = LIVENESS_MIN_POSE_STD,
        min_ear_std: float = LIVENESS_MIN_EAR_STD,
        verification_ttl: float = LIVENESS_VERIFICATION_TTL_SECONDS,
        track_timeout: float = TRACK_TIMEOUT_SECONDS,
        head_turn_min_deg: float = HEAD_TURN_CHALLENGE_MIN_DEG,
        challenge_policy: str = "random",
        session_ttl: float = SESSION_TRACK_TTL_SECONDS,
        max_tracks_per_session: int = MAX_TRACKS_PER_SESSION,
        max_sessions: int = MAX_TRACKED_SESSIONS,
    ):
        self.ear_low = ear_low
        self.ear_high = ear_high
        self.blink_min_frames = blink_min_frames
        self.blink_max_frames = blink_max_frames
        self.min_pose_std = min_pose_std
        self.min_ear_std = min_ear_std
        self.verification_ttl = verification_ttl
        self.track_timeout = track_timeout
        self.head_turn_min_deg = head_turn_min_deg
        self.challenge_policy = (
            challenge_policy if challenge_policy in ("random", "blink", "turn") else "random"
        )
        self.session_ttl = session_ttl
        self.max_tracks_per_session = max(1, int(max_tracks_per_session))
        self.max_sessions = max(1, int(max_sessions))

        self._lock = threading.RLock()
        self._sessions: dict[str, dict[int, _FaceTrack]] = {}
        self._next_track_id = 1
        self._last_global_prune_ts = 0.0

    def _pick_challenge(self) -> str:
        if self.challenge_policy in ("blink", "turn"):
            return self.challenge_policy
        return random.choice(("blink", "turn"))

    def _prune_stale_locked(self, tracks: dict[int, _FaceTrack], now: float) -> int:
        stale = [
            tid
            for tid, tr in tracks.items()
            if (now - tr.last_seen_ts) > self.track_timeout
        ]
        for tid in stale:
            del tracks[tid]
        evicted = len(stale)
        if len(tracks) > self.max_tracks_per_session:
            overflow = len(tracks) - self.max_tracks_per_session
            oldest = sorted(tracks.items(), key=lambda item: item[1].last_seen_ts)[:overflow]
            for tid, _ in oldest:
                del tracks[tid]
                evicted += 1
        return evicted

    def _prune_all_sessions_locked(self, now: float) -> int:
        evicted = 0
        empty_sessions = []
        session_last_seen: list[tuple[str, float]] = []
        for sid, tracks in self._sessions.items():
            evicted += self._prune_stale_locked(tracks, now)
            if not tracks:
                empty_sessions.append(sid)
                continue
            latest = max(tr.last_seen_ts for tr in tracks.values())
            if (now - latest) > self.session_ttl:
                empty_sessions.append(sid)
                evicted += len(tracks)
            else:
                session_last_seen.append((sid, latest))

        for sid in empty_sessions:
            self._sessions.pop(sid, None)

        if len(self._sessions) > self.max_sessions:
            overflow = len(self._sessions) - self.max_sessions
            session_last_seen.sort(key=lambda item: item[1])
            for sid, _ in session_last_seen[:overflow]:
                evicted += len(self._sessions.get(sid, {}))
                self._sessions.pop(sid, None)

        self._last_global_prune_ts = now
        return evicted

    def prune(self, now: Optional[float] = None) -> int:
        """Evict expired tracks and inactive sessions to keep memory bounded."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            return self._prune_all_sessions_locked(ts)

    def match_or_create_track(
        self,
        session_id: str,
        bbox: tuple[int, int, int, int],
        frame_diag: float,
        num_faces: int = 1,
        now: Optional[float] = None,
    ) -> int:
        """
        Associate a detected bounding box with an active spatial track in `session_id`
        using IoU + center proximity, or allocate a fresh track ID.
        """
        ts = time.monotonic() if now is None else now
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        max_dist = max(80.0, frame_diag * (0.26 if num_faces == 1 else 0.18))

        with self._lock:
            if (ts - self._last_global_prune_ts) >= 5.0 or len(self._sessions) >= self.max_sessions:
                self._prune_all_sessions_locked(ts)
            tracks = self._sessions.setdefault(session_id, {})
            self._prune_stale_locked(tracks, ts)

            best_tid = None
            best_score = -1.0
            best_dist = float("inf")
            for tid, tr in tracks.items():
                iou = bbox_iou(bbox, tr.bbox)
                d = math.hypot(cx - tr.center[0], cy - tr.center[1])
                if iou >= 0.25 and iou > best_score:
                    best_score = iou
                    best_tid = tid
                elif best_score < 0.25 and d < max_dist and d < best_dist:
                    best_dist = d
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_track_id
                self._next_track_id += 1
                tracks[best_tid] = _FaceTrack(
                    track_id=best_tid,
                    bbox=bbox,
                    center=(cx, cy),
                    last_seen_ts=ts,
                    challenge_type=self._pick_challenge(),
                )
            else:
                tracks[best_tid].bbox = bbox
                tracks[best_tid].center = (cx, cy)
                tracks[best_tid].last_seen_ts = ts

            return best_tid

    def update(
        self,
        session_id: str,
        track_id: int,
        ear: Optional[float],
        yaw: Optional[float] = None,
        pitch: Optional[float] = None,
        now: Optional[float] = None,
    ) -> LivenessStatus:
        """
        Update rolling EAR blink state, randomized head-turn yaw shift, and
        head-pose variance for `track_id`, returning its current `LivenessStatus`.
        """
        ts = time.monotonic() if now is None else now
        with self._lock:
            tracks = self._sessions.setdefault(session_id, {})
            tr = tracks.get(track_id)
            if tr is None:
                tr = _FaceTrack(
                    track_id=track_id,
                    bbox=(0, 0, 0, 0),
                    center=(0.0, 0.0),
                    last_seen_ts=ts,
                    challenge_type=self._pick_challenge(),
                )
                tracks[track_id] = tr
            tr.last_seen_ts = ts

            blink_just_detected = False
            if ear is not None:
                tr.ear_history.append(float(ear))
                if ear < self.ear_low:
                    tr.closed_frames += 1
                    tr.transitional_frames = 0
                    tr.awaiting_recovery = (
                        self.blink_min_frames <= tr.closed_frames <= self.blink_max_frames
                    )
                else:
                    if tr.awaiting_recovery and ear > self.ear_high:
                        blink_just_detected = True
                        tr.blink_count += 1
                        tr.last_blink_ts = ts
                        tr.closed_frames = 0
                        tr.transitional_frames = 0
                        tr.awaiting_recovery = False
                    elif tr.awaiting_recovery and ear >= self.ear_low:
                        tr.transitional_frames += 1
                        if tr.transitional_frames > 1:
                            tr.closed_frames = 0
                            tr.transitional_frames = 0
                            tr.awaiting_recovery = False
                    else:
                        tr.closed_frames = 0
                        tr.transitional_frames = 0
                        tr.awaiting_recovery = False

            turn_just_detected = False
            yaw_delta = 0.0
            if yaw is not None:
                yf = float(yaw)
                if tr.initial_yaw is None:
                    tr.initial_yaw = yf
                yaw_delta = abs(yf - tr.initial_yaw)
                if yaw_delta > tr.max_yaw_delta:
                    tr.max_yaw_delta = yaw_delta
                if yaw_delta >= self.head_turn_min_deg:
                    if tr.last_turn_ts is None:
                        turn_just_detected = True
                    tr.last_turn_ts = ts

            if yaw is not None and pitch is not None:
                tr.pose_history.append((float(yaw), float(pitch)))

            pose_variance = 0.0
            pose_std = 0.0
            if len(tr.pose_history) >= 2:
                arr = np.asarray(tr.pose_history, dtype=np.float64)
                var_yaw = float(np.var(arr[:, 0]))
                var_pitch = float(np.var(arr[:, 1]))
                pose_variance = var_yaw + var_pitch
                pose_std = math.sqrt(pose_variance)

            ear_std = 0.0
            if len(tr.ear_history) >= 2:
                ear_window = list(tr.ear_history)[-LIVENESS_POSE_WINDOW:]
                ear_std = float(np.std(np.asarray(ear_window, dtype=np.float64)))

            is_static = (
                len(tr.pose_history) >= 6
                and pose_std < self.min_pose_std
                and ear_std < self.min_ear_std
                and not blink_just_detected
                and not turn_just_detected
            )
            if is_static:
                tr.last_blink_ts = None
                tr.last_turn_ts = None

            blink_fresh = (
                tr.last_blink_ts is not None
                and (ts - tr.last_blink_ts) <= self.verification_ttl
                and not is_static
            )
            turn_fresh = (
                tr.last_turn_ts is not None
                and (ts - tr.last_turn_ts) <= self.verification_ttl
                and not is_static
            )

            if tr.challenge_type == "turn":
                verified = turn_fresh
                challenge_prompt = "Verifying... Turn head slightly"
                status = "verified" if verified else "turn_required"
            else:
                verified = blink_fresh
                challenge_prompt = "Verifying... Blink to confirm"
                status = "verified" if verified else "blink_required"

            return LivenessStatus(
                track_id=track_id,
                ear=round(float(ear), 3) if ear is not None else None,
                blink_detected=blink_just_detected,
                blink_count=tr.blink_count,
                pose_variance=round(pose_variance, 4),
                pose_std=round(pose_std, 4),
                is_static=is_static,
                liveness_verified=verified,
                status=status,
                challenge_type=tr.challenge_type,
                challenge_prompt=challenge_prompt,
                yaw_delta=round(yaw_delta, 1),
                turn_detected=turn_just_detected,
            )

    def push_candidate(
        self,
        session_id: str,
        track_id: int,
        person_id: Optional[int],
    ) -> int:
        """
        Record a candidate `person_id` vote on `track_id` and return the vote count
        in the rolling confirmation window. Resets challenge tokens on identity change.
        """
        with self._lock:
            tr = self._sessions.get(session_id, {}).get(track_id)
            if tr is None:
                return 0
            if person_id is None:
                tr.candidate_history.clear()
                tr.last_person_id = None
                return 0
            if tr.last_person_id is not None and tr.last_person_id != person_id:
                tr.candidate_history.clear()
                tr.last_blink_ts = None
                tr.last_turn_ts = None
                tr.initial_yaw = None
                tr.max_yaw_delta = 0.0
                tr.verified_until_ts = None
                tr.verified_person_id = None
                tr.verified_person_meta = None
                tr.verified_scan_result = None
            tr.last_person_id = person_id
            tr.candidate_history.append(person_id)
            return tr.candidate_history.count(person_id)

    def invalidate_track_verification(self, session_id: str, track_id: int) -> None:
        """Clear candidate votes and any verified/liveness cache after a spoof block."""
        with self._lock:
            tr = self._sessions.get(session_id, {}).get(track_id)
            if tr is not None:
                tr.candidate_history.clear()
                tr.last_person_id = None
                tr.verified_until_ts = None
                tr.verified_person_id = None
                tr.verified_person_meta = None
                tr.verified_scan_result = None
                tr.last_blink_ts = None
                tr.last_turn_ts = None

    def should_log_spoof(
        self,
        session_id: str,
        track_id: int,
        cooldown_seconds: float = SPOOF_LOG_COOLDOWN_SECONDS,
        now: Optional[float] = None,
    ) -> bool:
        """Return True at most once per `cooldown_seconds` for a spoofed face track."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            tracks = self._sessions.setdefault(session_id, {})
            tr = tracks.get(track_id)
            if tr is None:
                return True
            if tr.last_spoof_log_ts is not None and (ts - tr.last_spoof_log_ts) < cooldown_seconds:
                return False
            tr.last_spoof_log_ts = ts
            return True

    def get_recent_verification(
        self,
        session_id: str,
        track_id: int,
        bbox: tuple[int, int, int, int],
        now: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Return cached verification metadata when `track_id` was recently marked
        within `VERIFIED_REEMBED_COOLDOWN_SECONDS` and still overlaps `bbox`.
        """
        ts = time.monotonic() if now is None else now
        with self._lock:
            tr = self._sessions.get(session_id, {}).get(track_id)
            if tr is None or tr.verified_until_ts is None or tr.verified_person_id is None:
                return None
            if ts > tr.verified_until_ts:
                tr.verified_until_ts = None
                return None
            if bbox_iou(tr.bbox, bbox) < 0.40:
                tr.verified_until_ts = None
                return None
            return {
                "person_id": tr.verified_person_id,
                "person_meta": tr.verified_person_meta,
                "scan": tr.verified_scan_result,
            }

    def mark_track_verified(
        self,
        session_id: str,
        track_id: int,
        person_id: int,
        person_meta: dict,
        scan_result: dict,
        cooldown_seconds: float = VERIFIED_REEMBED_COOLDOWN_SECONDS,
        now: Optional[float] = None,
    ) -> None:
        """Cache recent verification on `track_id` so ArcFace can skip redundant passes."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            tr = self._sessions.get(session_id, {}).get(track_id)
            if tr is not None:
                tr.verified_until_ts = ts + cooldown_seconds
                tr.verified_person_id = person_id
                tr.verified_person_meta = dict(person_meta)
                tr.verified_scan_result = dict(scan_result)

    def consume_blink(self, session_id: str, track_id: int) -> None:
        """Clear the active liveness challenge tokens for `track_id`."""
        with self._lock:
            tr = self._sessions.get(session_id, {}).get(track_id)
            if tr is not None:
                tr.last_blink_ts = None
                tr.last_turn_ts = None
                tr.initial_yaw = None
                tr.max_yaw_delta = 0.0
                tr.challenge_type = self._pick_challenge()

    def clear_session(self, session_id: Optional[str] = None) -> None:
        """Clear all tracks for `session_id`, or all sessions when omitted."""
        with self._lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)
