"""
Passive Mobile Screen & Photo Presentation Attack Detection (Anti-Spoofing) for TrueMark.

Fuses four lightweight OpenCV + MediaPipe cues into a continuous spoof score in [0.0, 1.0]:
  1. Phone bezel & backlit rectangular frame detection around expanded face region
  2. 2D FFT Moire & subpixel periodic grid harmonic peak detection
  3. Non-eye specular glare, screen blue-cast, YCrCb chroma compression, and texture flatness
  4. MediaPipe 3D z-depth relief + 12-anchor affine planar motion & outer-ring rigid sync

Applies per-track 3-frame rolling temporal smoothing so single-frame glitches do not
false-trigger on genuine students while sustained mobile screens / photos are blocked
before ArcFace recognition runs.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from .config import (
    LEFT_EYE_LANDMARKS,
    RIGHT_EYE_LANDMARKS,
    SPOOF_MAX_TRACKS,
    SPOOF_ROLLING_WINDOW,
    SPOOF_SENSITIVITY_PRESETS,
    SPOOF_SIGNAL_WEIGHTS,
    VALID_SPOOF_SENSITIVITIES,
)

# 12 stable 2D facial anchors for affine planar vs. 3D parallax check
_ANCHOR_INDICES = (1, 4, 33, 133, 263, 362, 61, 291, 152, 10, 234, 454)
_DEPTH_OUTER_INDICES = (33, 263, 234, 454, 152)

_FFT_SIZE = 128
_HANNING_1D = np.hanning(_FFT_SIZE)
_HANNING_2D = np.outer(_HANNING_1D, _HANNING_1D)
_YY, _XX = np.ogrid[:_FFT_SIZE, :_FFT_SIZE]
_FFT_RADIUS = np.sqrt((_XX - _FFT_SIZE / 2.0) ** 2 + (_YY - _FFT_SIZE / 2.0) ** 2)
_FFT_BAND_MASK = (_FFT_RADIUS >= 12.0) & (_FFT_RADIUS <= 56.0)
_FFT_HIGH_MASK = (_FFT_RADIUS >= 22.0) & (_FFT_RADIUS <= 56.0)


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def _ramp(val: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    return _clamp01((val - low) / (high - low))


def _lm_xyz(lm) -> tuple[float, float, float]:
    if hasattr(lm, "x"):
        return float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))
    if len(lm) >= 3:
        return float(lm[0]), float(lm[1]), float(lm[2])
    return float(lm[0]), float(lm[1]), 0.0


@dataclass
class _SpoofTrackState:
    scores: deque = field(default_factory=lambda: deque(maxlen=SPOOF_ROLLING_WINDOW))
    last_seen_ts: float = 0.0
    prev_gray_small: Optional[np.ndarray] = None
    prev_scale: float = 1.0
    prev_center: Optional[tuple[float, float]] = None
    prev_anchors: Optional[np.ndarray] = None
    prev_bbox_small: Optional[tuple[int, int, int, int]] = None
    prev_outer_small: Optional[tuple[int, int, int, int]] = None
    last_motion_flatness: float = 0.0


class MobileScreenSpoofDetector:
    """
    Stateless + temporally smoothed presentation attack detector targeting
    smartphone screens, tablet displays, and printed photos.
    """

    def __init__(self, track_timeout: float = 6.0, max_tracks: int = SPOOF_MAX_TRACKS):
        self.track_timeout = track_timeout
        self.max_tracks = max(1, int(max_tracks))
        self._lock = threading.RLock()
        self._tracks: dict[tuple[str, int], _SpoofTrackState] = {}

    def clear_session(self, session_id: Optional[str] = None) -> None:
        """Clear spoof tracking history for a session or all sessions."""
        with self._lock:
            if session_id is None:
                self._tracks.clear()
            else:
                keys = [k for k in self._tracks if k[0] == session_id]
                for k in keys:
                    del self._tracks[k]

    def prune(self, now: Optional[float] = None) -> int:
        """Evict expired or overflow spoof track buffers to cap memory usage."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            return self._prune_locked(ts)

    def _prune_locked(self, now: float) -> int:
        stale = [
            k
            for k, st in self._tracks.items()
            if (now - st.last_seen_ts) > self.track_timeout
        ]
        for k in stale:
            del self._tracks[k]
        evicted = len(stale)
        if len(self._tracks) > self.max_tracks:
            overflow = len(self._tracks) - self.max_tracks
            oldest = sorted(self._tracks.items(), key=lambda item: item[1].last_seen_ts)[:overflow]
            for k, _ in oldest:
                del self._tracks[k]
                evicted += 1
        return evicted

    def _get_track_locked(
        self,
        session_id: str,
        track_id: int,
        now: float,
    ) -> _SpoofTrackState:
        self._prune_locked(now)

        key = (session_id, track_id)
        st = self._tracks.get(key)
        if st is None:
            if len(self._tracks) >= self.max_tracks:
                oldest_key = min(self._tracks.items(), key=lambda item: item[1].last_seen_ts)[0]
                del self._tracks[oldest_key]
            st = _SpoofTrackState(last_seen_ts=now)
            self._tracks[key] = st
        st.last_seen_ts = now
        return st

    # ------------------------------------------------------------------
    # Signal 1: Phone Bezel & Backlit Rectangular Frame Detection
    # ------------------------------------------------------------------

    @staticmethod
    def _score_screen_bezel(
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        raw_bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> float:
        if frame_bgr is None or frame_bgr.size == 0:
            return 0.0

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)

        pad_x = int(round(bw * 0.55))
        pad_y = int(round(bh * 0.55))
        ox1 = max(0, x1 - pad_x)
        oy1 = max(0, y1 - pad_y)
        ox2 = min(w, x2 + pad_x)
        oy2 = min(h, y2 + pad_y)

        roi = frame_bgr[oy1:oy2, ox1:ox2]
        rw, rh = ox2 - ox1, oy2 - oy1
        if rw < 60 or rh < 60:
            return 0.0

        # Inner face core excluded so glasses / facial contours do not act as screen bezels
        core = raw_bbox if raw_bbox is not None else (
            int(x1 + bw * 0.16),
            int(y1 + bh * 0.16),
            int(x2 - bw * 0.16),
            int(y2 - bh * 0.16),
        )
        ix1 = core[0] - ox1
        iy1 = core[1] - oy1
        ix2 = core[2] - ox1
        iy2 = core[3] - oy1
        fcx = (ix1 + ix2) / 2.0
        fcy = (iy1 + iy2) / 2.0

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
        edges = cv2.Canny(blur, 45, 135)

        min_dim = min(rw, rh)
        min_len = max(24, int(round(min_dim * 0.22)))
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180.0,
            threshold=max(24, int(round(min_dim * 0.15))),
            minLineLength=min_len,
            maxLineGap=max(10, int(round(min_dim * 0.08))),
        )
        if lines is None or len(lines) == 0:
            return 0.0

        side_strength = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
        side_backlit = {"top": False, "bottom": False, "left": False, "right": False}

        for seg in lines:
            lx1, ly1, lx2, ly2 = [int(v) for v in seg[0]]
            dx = lx2 - lx1
            dy = ly2 - ly1
            length = math.hypot(dx, dy)
            if length < min_len:
                continue

            mx = (lx1 + lx2) / 2.0
            my = (ly1 + ly2) / 2.0
            # Skip segments cutting directly across the inner face core
            if (ix1 + 4) < mx < (ix2 - 4) and (iy1 + 4) < my < (iy2 - 4):
                continue

            ang = abs(math.degrees(math.atan2(dy, dx)))
            if ang > 90.0:
                ang = 180.0 - ang

            if ang <= 12.0:
                # Near-horizontal border segment
                if iy1 <= my <= iy2 and ix1 < mx < ix2:
                    continue
                side = "top" if my < fcy else "bottom"
                x_lo = max(0, min(lx1, lx2))
                x_hi = min(rw, max(lx1, lx2))
                if x_hi - x_lo < 10:
                    continue
                y_mid = int(round(my))
                if side == "top":
                    away = gray[max(0, y_mid - 10) : max(1, y_mid - 2), x_lo:x_hi]
                    toward = gray[min(rh - 1, y_mid + 2) : min(rh, y_mid + 12), x_lo:x_hi]
                else:
                    toward = gray[max(0, y_mid - 12) : max(1, y_mid - 2), x_lo:x_hi]
                    away = gray[min(rh - 1, y_mid + 2) : min(rh, y_mid + 10), x_lo:x_hi]
                if toward.size == 0 or away.size == 0:
                    continue
                lum_diff = float(np.mean(toward)) - float(np.mean(away))
                abs_diff = abs(lum_diff)
                if abs_diff < 16.0:
                    continue
                strength = _ramp(length / max(min_dim, 1), 0.22, 0.58) * _ramp(abs_diff, 14.0, 55.0)
                if lum_diff >= 18.0:
                    side_backlit[side] = True
                    strength = min(1.0, strength * 1.15)
                side_strength[side] = max(side_strength[side], strength)

            elif abs(90.0 - ang) <= 12.0:
                # Near-vertical border segment
                if ix1 <= mx <= ix2 and iy1 < my < iy2:
                    continue
                side = "left" if mx < fcx else "right"
                y_lo = max(0, min(ly1, ly2))
                y_hi = min(rh, max(ly1, ly2))
                if y_hi - y_lo < 10:
                    continue
                x_mid = int(round(mx))
                if side == "left":
                    away = gray[y_lo:y_hi, max(0, x_mid - 10) : max(1, x_mid - 2)]
                    toward = gray[y_lo:y_hi, min(rw - 1, x_mid + 2) : min(rw, x_mid + 12)]
                else:
                    toward = gray[y_lo:y_hi, max(0, x_mid - 12) : max(1, x_mid - 2)]
                    away = gray[y_lo:y_hi, min(rw - 1, x_mid + 2) : min(rw, x_mid + 10)]
                if toward.size == 0 or away.size == 0:
                    continue
                lum_diff = float(np.mean(toward)) - float(np.mean(away))
                abs_diff = abs(lum_diff)
                if abs_diff < 16.0:
                    continue
                strength = _ramp(length / max(min_dim, 1), 0.22, 0.58) * _ramp(abs_diff, 14.0, 55.0)
                if lum_diff >= 18.0:
                    side_backlit[side] = True
                    strength = min(1.0, strength * 1.15)
                side_strength[side] = max(side_strength[side], strength)

        active_sides = [s for s, val in side_strength.items() if val >= 0.25]
        num_sides = len(active_sides)
        if num_sides == 0:
            return 0.0
        if num_sides == 1:
            # Single background line (e.g., doorframe or whiteboard) must stay very low
            return round(min(0.14, side_strength[active_sides[0]] * 0.14), 3)

        horiz_pair = side_strength["top"] >= 0.25 and side_strength["bottom"] >= 0.25
        vert_pair = side_strength["left"] >= 0.25 and side_strength["right"] >= 0.25
        backlit_count = sum(1 for s in active_sides if side_backlit[s])
        mean_strength = float(np.mean([side_strength[s] for s in active_sides]))

        base = 0.0
        if num_sides >= 4:
            base = 0.86
        elif num_sides == 3:
            base = 0.74
        elif horiz_pair or vert_pair:
            base = 0.60
        else:
            # 2 adjacent sides (L-corner): require backlit contrast to score significantly
            base = 0.36 if backlit_count >= 1 else 0.20

        backlit_bonus = 0.12 if backlit_count >= 2 else (0.06 if backlit_count == 1 else -0.10)
        score = _clamp01(base * (0.65 + 0.35 * mean_strength) + backlit_bonus)
        return round(score, 3)

    # ------------------------------------------------------------------
    # Signal 2: 2D FFT Moire & Subpixel Grid Harmonic Analysis
    # ------------------------------------------------------------------

    @staticmethod
    def _score_moire_fft(crop_bgr: np.ndarray) -> float:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0

        ch, cw = crop_bgr.shape[:2]
        if ch < 24 or cw < 24:
            return 0.0

        # Use central 82% of face crop to focus on skin/display pixels
        mx = int(cw * 0.09)
        my = int(ch * 0.09)
        inner = crop_bgr[my : max(my + 8, ch - my), mx : max(mx + 8, cw - mx)]
        gray = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)
        interp = cv2.INTER_AREA if min(gray.shape[:2]) >= _FFT_SIZE else cv2.INTER_LINEAR
        gray128 = cv2.resize(gray, (_FFT_SIZE, _FFT_SIZE), interpolation=interp).astype(np.float64)

        windowed = (gray128 - float(np.mean(gray128))) * _HANNING_2D
        fshift = np.fft.fftshift(np.fft.fft2(windowed))
        mag = np.log1p(np.abs(fshift))

        band_vals = mag[_FFT_BAND_MASK]
        if band_vals.size == 0:
            return 0.0

        med = float(np.median(band_vals)) + 1e-6
        max_val = float(np.max(band_vals))
        peak_ratio = max_val / med

        # Local prominence detects narrowband periodic OLED/LCD Moire harmonics
        # without misclassifying broadband white/sensor noise.
        local_bg = cv2.GaussianBlur(mag, (9, 9), 2.5)
        prom = mag - local_bg
        band_prom = prom[_FFT_BAND_MASK]
        max_prom = float(np.max(band_prom))
        k = min(4, band_prom.size)
        top_prom = float(np.mean(np.partition(band_prom, -k)[-k:]))

        # Energy ratio in mid-to-high spatial frequencies [22..56 px]
        amp_sq = np.square(np.maximum(0.0, np.expm1(mag)))
        e_total = float(np.sum(amp_sq[_FFT_BAND_MASK])) + 1e-9
        e_high = float(np.sum(amp_sq[_FFT_HIGH_MASK]))
        high_ratio = e_high / e_total

        prom_score = _ramp(max_prom, 1.8, 3.8)
        cluster_score = _ramp(top_prom, 1.15, 2.7)
        ratio_score = _ramp(peak_ratio, 1.55, 2.45)
        energy_score = _ramp(high_ratio, 0.36, 0.70)

        # Require spectral salience (narrow peaks) so uniform synthetic noise stays low
        harmonic_gate = _clamp01(0.60 * prom_score + 0.40 * cluster_score)
        score = 0.60 * harmonic_gate + 0.22 * ratio_score * max(0.35, harmonic_gate) + 0.18 * energy_score * max(0.25, harmonic_gate)
        return round(_clamp01(score), 3)

    # ------------------------------------------------------------------
    # Signal 3: Non-Eye Screen Glare, Blue Cast & Chroma Anomalies
    # ------------------------------------------------------------------

    @staticmethod
    def _build_non_eye_mask(
        crop_shape: tuple[int, int],
        bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
        landmarks: Optional[Sequence],
    ) -> np.ndarray:
        ch, cw = crop_shape
        fh, fw = frame_shape
        x1, y1, _, _ = bbox
        mask = np.ones((ch, cw), dtype=np.uint8)

        if landmarks is not None and len(landmarks) >= 388:
            for indices in (LEFT_EYE_LANDMARKS, RIGHT_EYE_LANDMARKS):
                pts_x = []
                pts_y = []
                for idx in indices:
                    lx, ly, _ = _lm_xyz(landmarks[idx])
                    pts_x.append(lx * fw - x1)
                    pts_y.append(ly * fh - y1)
                ex1, ex2 = min(pts_x), max(pts_x)
                ey1, ey2 = min(pts_y), max(pts_y)
                ew = max(6.0, ex2 - ex1)
                eh = max(4.0, ey2 - ey1)
                rx1 = max(0, int(round(ex1 - ew * 0.55)))
                rx2 = min(cw, int(round(ex2 + ew * 0.55)))
                ry1 = max(0, int(round(ey1 - eh * 1.45)))
                ry2 = min(ch, int(round(ey2 + eh * 1.45)))
                if rx2 > rx1 and ry2 > ry1:
                    mask[ry1:ry2, rx1:rx2] = 0
        else:
            # Conservative eyeglasses zone fallback when landmarks aren't present
            ry1, ry2 = int(ch * 0.22), int(ch * 0.48)
            rx1, rx2 = int(cw * 0.12), int(cw * 0.88)
            if ry2 > ry1 and rx2 > rx1:
                mask[ry1:ry2, rx1:rx2] = 0

        return mask

    @classmethod
    def _score_color_glare(
        cls,
        crop_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        frame_shape: tuple[int, int],
        landmarks: Optional[Sequence] = None,
    ) -> float:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0.0
        ch, cw = crop_bgr.shape[:2]
        if ch < 24 or cw < 24:
            return 0.0

        non_eye_mask = cls._build_non_eye_mask((ch, cw), bbox, frame_shape, landmarks)
        non_eye_area = int(np.count_nonzero(non_eye_mask))
        if non_eye_area < 50:
            non_eye_mask[:] = 1
            non_eye_area = ch * cw

        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
        ycrcb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2YCrCb)

        v_chan = hsv[:, :, 2]
        s_chan = hsv[:, :, 1]

        # Continuous glass specular highlights (V > 238, S < 38) outside eyeglass bands
        glare_bin = ((v_chan > 238) & (s_chan < 38) & (non_eye_mask > 0)).astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        glare_clean = cv2.morphologyEx(glare_bin, cv2.MORPH_OPEN, kernel)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(glare_clean, connectivity=8)
        min_patch = max(14, int(round(non_eye_area * 0.002)))
        glare_pixels = 0
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area >= min_patch:
                glare_pixels += area
        glare_ratio = glare_pixels / float(non_eye_area)
        glare_sub = _ramp(glare_ratio, 0.012, 0.11)

        # Screen LED blue-to-red backlight cast on visible pixels
        lit_mask = (v_chan > 45) & (non_eye_mask > 0)
        if int(np.count_nonzero(lit_mask)) > 40:
            b_vals = crop_bgr[:, :, 0][lit_mask].astype(np.float32)
            g_vals = crop_bgr[:, :, 1][lit_mask].astype(np.float32)
            r_vals = crop_bgr[:, :, 2][lit_mask].astype(np.float32)
            mean_b = float(np.mean(b_vals))
            mean_g = float(np.mean(g_vals))
            mean_r = float(np.mean(r_vals))
            blue_ratio = mean_b / max(mean_r, 15.0)
            cool_excess = (mean_b - mean_r) / max(mean_b + mean_g + mean_r, 30.0)
            blue_sub = 0.65 * _ramp(blue_ratio, 0.99, 1.24) + 0.35 * _ramp(cool_excess, 0.02, 0.14)
        else:
            blue_sub = 0.0

        # YCrCb skin-chroma compression + abnormal peak concentration
        ne_bool = non_eye_mask > 0
        cr_vals = ycrcb[:, :, 2][ne_bool].astype(np.float32)
        cb_vals = ycrcb[:, :, 1][ne_bool].astype(np.float32)
        chroma_spread = float(np.std(cr_vals)) + float(np.std(cb_vals))
        # Real color faces usually show >= 10 combined Cb/Cr std; skip penalty if strictly monochrome test crop
        is_monochrome = chroma_spread < 0.5
        chroma_sub = 0.0 if is_monochrome else _ramp(10.0 - chroma_spread, 1.0, 6.5)

        # Multi-scale texture smoothness / re-compression flatness
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        flat_sub = _ramp(28.0 - lap_var, 4.0, 24.0)

        score = 0.46 * glare_sub + 0.26 * blue_sub + 0.14 * chroma_sub + 0.14 * flat_sub
        return round(_clamp01(score), 3)

    # ------------------------------------------------------------------
    # Signal 4: 3D Z-Depth Relief & 12-Anchor Planar Motion + Outer-Ring Sync
    # ------------------------------------------------------------------

    def _score_3d_flatness(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        raw_bbox: Optional[tuple[int, int, int, int]],
        landmarks: Optional[Sequence],
        session_id: str,
        track_id: Optional[int],
        now: float,
    ) -> float:
        fh, fw = frame_bgr.shape[:2]

        # Cue A: Normalized 3D z-depth relief across face anchors
        depth_sub = 0.0
        if landmarks is not None and len(landmarks) >= 455:
            x33, y33, _ = _lm_xyz(landmarks[33])
            x263, y263, _ = _lm_xyz(landmarks[263])
            iod = math.hypot(x33 - x263, y33 - y263)
            if iod > 1e-4:
                _, _, z_nose = _lm_xyz(landmarks[1])
                z_outer = float(np.mean([_lm_xyz(landmarks[i])[2] for i in _DEPTH_OUTER_INDICES]))
                relief = (z_outer - z_nose) / iod
                # Real faces have nose substantially proud of outer cheeks/chin
                if relief < 0.16:
                    depth_sub = _ramp(0.16 - relief, 0.02, 0.14)

        if track_id is None:
            return round(_clamp01(0.45 * depth_sub), 3)

        # Prepare downscaled grayscale for fast LK optical flow + outer-ring check
        scale = min(1.0, 320.0 / max(fw, 1))
        sw = max(32, int(round(fw * scale)))
        sh = max(32, int(round(fh * scale)))
        gray_full = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray_full, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray_full

        bx1, by1, bx2, by2 = bbox
        cx = (bx1 + bx2) / 2.0
        cy = (by1 + by2) / 2.0
        face_w = max(20.0, float(bx2 - bx1))

        anchors_curr: Optional[np.ndarray] = None
        if landmarks is not None and len(landmarks) >= 455:
            pts = []
            for idx in _ANCHOR_INDICES:
                lx, ly, _ = _lm_xyz(landmarks[idx])
                pts.append([lx * fw * scale, ly * fh * scale])
            anchors_curr = np.asarray(pts, dtype=np.float32)

        outer_pad_x = int(round((bx2 - bx1) * 0.55))
        outer_pad_y = int(round((by2 - by1) * 0.55))
        curr_bbox_s = (
            max(0, int(round(bx1 * scale))),
            max(0, int(round(by1 * scale))),
            min(sw, int(round(bx2 * scale))),
            min(sh, int(round(by2 * scale))),
        )
        curr_outer_s = (
            max(0, int(round((bx1 - outer_pad_x) * scale))),
            max(0, int(round((by1 - outer_pad_y) * scale))),
            min(sw, int(round((bx2 + outer_pad_x) * scale))),
            min(sh, int(round((by2 + outer_pad_y) * scale))),
        )

        with self._lock:
            tr = self._get_track_locked(session_id, track_id, now)
            motion_flat = tr.last_motion_flatness * 0.85

            if (
                tr.prev_gray_small is not None
                and tr.prev_gray_small.shape == gray_small.shape
                and tr.prev_center is not None
                and tr.prev_outer_small is not None
                and tr.prev_bbox_small is not None
            ):
                fdx = cx - tr.prev_center[0]
                fdy = cy - tr.prev_center[1]
                face_disp = math.hypot(fdx, fdy)

                if face_disp > 6.0:
                    fdx_s = fdx * tr.prev_scale
                    fdy_s = fdy * tr.prev_scale

                    planar_sub = 0.0
                    if anchors_curr is not None and tr.prev_anchors is not None:
                        mat, _ = cv2.estimateAffinePartial2D(
                            tr.prev_anchors,
                            anchors_curr,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=3.0,
                        )
                        if mat is not None:
                            ones = np.ones((len(tr.prev_anchors), 1), dtype=np.float32)
                            pts_h = np.hstack([tr.prev_anchors, ones])
                            pred = pts_h @ mat.T
                            err = np.linalg.norm(pred - anchors_curr, axis=1)
                            med_err_norm = float(np.median(err)) / max(face_w * scale, 10.0)
                            # Rigid planar screen has minimal non-rigid parallax error
                            planar_sub = _ramp(0.015 - med_err_norm, 0.0, 0.012)

                    # Check whether surrounding ring outside face box moves rigidly WITH the face
                    outer_sync_sub = 0.0
                    ox1, oy1, ox2, oy2 = tr.prev_outer_small
                    ix1, iy1, ix2, iy2 = tr.prev_bbox_small
                    ring_mask = np.zeros_like(tr.prev_gray_small, dtype=np.uint8)
                    if ox2 > ox1 and oy2 > oy1:
                        ring_mask[oy1:oy2, ox1:ox2] = 255
                        ring_mask[iy1:iy2, ix1:ix2] = 0
                        feats = cv2.goodFeaturesToTrack(
                            tr.prev_gray_small,
                            maxCorners=28,
                            qualityLevel=0.05,
                            minDistance=6,
                            mask=ring_mask,
                        )
                        if feats is not None and len(feats) >= 5:
                            nxt, status, _ = cv2.calcOpticalFlowPyrLK(
                                tr.prev_gray_small,
                                gray_small,
                                feats,
                                None,
                                winSize=(15, 15),
                                maxLevel=2,
                            )
                            valid = (status.ravel() == 1) if status is not None else np.zeros(len(feats), dtype=bool)
                            if int(np.count_nonzero(valid)) >= 4:
                                flow = nxt[valid].reshape(-1, 2) - feats[valid].reshape(-1, 2)
                                med_flow = np.median(flow, axis=0)
                                face_vec = np.array([fdx_s, fdy_s], dtype=np.float32)
                                f_norm = float(np.linalg.norm(face_vec))
                                o_norm = float(np.linalg.norm(med_flow))
                                if f_norm > 1.5 and o_norm > 0.5:
                                    cos_sim = float(np.dot(face_vec, med_flow) / (f_norm * o_norm))
                                    mag_diff = abs(o_norm - f_norm) / max(f_norm, 1.0)
                                    if cos_sim > 0.70 and mag_diff < 0.55:
                                        outer_sync_sub = _clamp01(cos_sim * (1.0 - mag_diff * 0.7))

                    if outer_sync_sub >= 0.35:
                        motion_flat = max(
                            motion_flat,
                            0.55 * outer_sync_sub + 0.45 * max(planar_sub, depth_sub),
                        )
                    elif planar_sub > 0.65 and depth_sub > 0.35:
                        motion_flat = max(motion_flat, 0.55 * planar_sub + 0.45 * depth_sub)
                    else:
                        # Real student moving cleanly against stationary room background
                        motion_flat *= 0.6

            tr.prev_gray_small = gray_small
            tr.prev_scale = scale
            tr.prev_center = (cx, cy)
            tr.prev_anchors = anchors_curr
            tr.prev_bbox_small = curr_bbox_s
            tr.prev_outer_small = curr_outer_s
            tr.last_motion_flatness = motion_flat

        combined = max(0.35 * depth_sub, motion_flat * 0.85 + depth_sub * 0.15)
        return round(_clamp01(combined), 3)

    # ------------------------------------------------------------------
    # Public Evaluation API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        frame_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        raw_bbox: Optional[tuple[int, int, int, int]] = None,
        landmarks: Optional[Sequence] = None,
        session_id: str = "default",
        track_id: Optional[int] = None,
        sensitivity: str = "balanced",
        now: Optional[float] = None,
    ) -> dict:
        """
        Evaluate passive mobile screen & photo spoofing cues for one detected face.

        Returns:
            {
                "is_spoof": bool,
                "borderline": bool,
                "spoof_score": float,
                "raw_score": float,
                "triggers": list[str],
                "signals": {
                    "bezel": float,
                    "moire": float,
                    "color_glare": float,
                    "flatness": float,
                },
            }
        """
        ts = time.monotonic() if now is None else now
        sens = sensitivity.strip().lower() if sensitivity else "balanced"
        if sens not in VALID_SPOOF_SENSITIVITIES:
            sens = "balanced"
        preset = SPOOF_SENSITIVITY_PRESETS[sens]
        block_thresh = preset["block"]
        borderline_thresh = preset["borderline"]

        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w, int(bbox[0])))
        y1 = max(0, min(h, int(bbox[1])))
        x2 = max(0, min(w, int(bbox[2])))
        y2 = max(0, min(h, int(bbox[3])))
        clamped_bbox = (x1, y1, x2, y2)
        crop_bgr = frame_bgr[y1:y2, x1:x2]

        bezel_score = self._score_screen_bezel(frame_bgr, clamped_bbox, raw_bbox=raw_bbox)
        moire_score = self._score_moire_fft(crop_bgr)
        color_glare_score = self._score_color_glare(
            crop_bgr, clamped_bbox, (h, w), landmarks=landmarks
        )
        flatness_score = self._score_3d_flatness(
            frame_bgr,
            clamped_bbox,
            raw_bbox=raw_bbox,
            landmarks=landmarks,
            session_id=session_id,
            track_id=track_id,
            now=ts,
        )

        raw_score = (
            SPOOF_SIGNAL_WEIGHTS["bezel"] * bezel_score
            + SPOOF_SIGNAL_WEIGHTS["moire"] * moire_score
            + SPOOF_SIGNAL_WEIGHTS["color_glare"] * color_glare_score
            + SPOOF_SIGNAL_WEIGHTS["flatness"] * flatness_score
        )
        if bezel_score >= 0.72 and (color_glare_score >= 0.45 or moire_score >= 0.45):
            raw_score = max(raw_score, 0.80)
        raw_score = round(_clamp01(raw_score), 3)

        # Rolling 3-frame temporal hysteresis per track prevents 1-frame glitches
        if track_id is not None:
            with self._lock:
                tr = self._get_track_locked(session_id, track_id, ts)
                tr.scores.append(raw_score)
                scores_list = list(tr.scores)

            rolling_avg = float(sum(scores_list) / len(scores_list))
            two_consec = (
                len(scores_list) >= 2
                and scores_list[-1] >= block_thresh
                and scores_list[-2] >= block_thresh
            )
            # Require at least 2 tracked frames to confirm a block; frame 1 high scores escalate via borderline
            is_spoof = len(scores_list) >= 2 and (rolling_avg >= block_thresh or two_consec)
            spoof_score = round(rolling_avg, 3)
            borderline = (not is_spoof) and (
                max(spoof_score, raw_score) >= borderline_thresh
            )
        else:
            spoof_score = raw_score
            is_spoof = spoof_score >= block_thresh
            borderline = (not is_spoof) and (spoof_score >= borderline_thresh)

        triggers = []
        if bezel_score >= 0.50:
            triggers.append("screen_bezel")
        if moire_score >= 0.45:
            triggers.append("moire_pattern")
        if color_glare_score >= 0.45:
            triggers.append("screen_glare")
        if flatness_score >= 0.45:
            triggers.append("planar_motion")
        if is_spoof and not triggers:
            top_signal = max(
                (
                    ("screen_bezel", bezel_score),
                    ("moire_pattern", moire_score),
                    ("screen_glare", color_glare_score),
                    ("planar_motion", flatness_score),
                ),
                key=lambda item: item[1],
            )[0]
            triggers.append(top_signal)

        return {
            "is_spoof": bool(is_spoof),
            "borderline": bool(borderline),
            "spoof_score": spoof_score,
            "raw_score": raw_score,
            "triggers": triggers,
            "signals": {
                "bezel": bezel_score,
                "moire": moire_score,
                "color_glare": color_glare_score,
                "flatness": flatness_score,
            },
        }
