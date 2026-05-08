"""
oasis_unified.py  —  OASIS Final Demo  (45° downward-camera edition)
=====================================================================

CAMERA SETUP
------------
Mount your camera at roughly 45° angle, pointing DOWN at the desk/table surface
where your hand rests.  The hand should fill ~30-50 % of the frame.

═══════════════════════════════════════════════════════════════
HOW TO PERFORM EACH GESTURE (read before using!)
═══════════════════════════════════════════════════════════════

  REST POSE (required before any gesture)
  ──────────────────────────────────────
  • Rest your hand flat on the desk, fingers relaxed and slightly spread.
  • Hold still for ~1 second so the FSM can learn your baseline.
  • The status line shows "base=N" — wait until N ≥ 12.

  TAP
  ───
  • From rest pose, press ONLY your INDEX finger firmly downward onto
    the desk (like tapping a key), then immediately lift it back.
  • Keep wrist and other fingers still.
  • The whole motion should take ~150–350 ms.
  • Do NOT curl your whole hand — only the index tip should move.

  DOUBLE TAP
  ──────────
  • Perform two TAP motions in quick succession (< 0.70 s apart).
  • Both taps must be recognised individually; the second upgrades them
    to DOUBLE_TAP automatically.

  SWIPE
  ─────
  • With your hand hovering slightly above the desk (or resting lightly),
    slide the WHOLE HAND left or right in a single smooth motion.
  • Move at least 20 % of the frame width; keep the motion horizontal
    (avoid dipping or lifting the wrist).
  • Takes ~100–300 ms at a moderate speed.

TROUBLESHOOTING
  • "base=N never reaches 12" → hold hand more still at the start.
  • Tap fires too easily       → increase TAP_NOISE_MULT to 4-5.
  • Tap never fires            → lower TAP_MIN_DISPLACEMENT to 0.07.
  • Swipe never fires          → lower SWIPE_X_SPEED to 0.25.
  • False swipes               → raise SWIPE_MIN_TRAVEL to 0.25.
═══════════════════════════════════════════════════════════════

Run:
    python oasis_unified.py                    # wireless UDP (demo mode)
    python oasis_unified.py --transport serial # wired serial (debug mode)

Architecture
------------
Thread 1  — IMU UDP receiver          → imu_buf deque
Thread 2  — Camera UDP + JPEG assem.  → cam_queue (complete BGR frames)
Main loop — MediaPipe detect           → GestureFSM
           — Phase-2 IMU trigger       → BootstrapState.predict()
           — Dashboard render          → cv2.imshow()
           — cv2.waitKey(15)           → 'q' to quit
"""

from __future__ import annotations

# ── stdlib ────────────────────────────────────────────────────────────────────
import collections
import csv
import datetime as dt
import json
import os
import pickle
import socket
import struct
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

# ── third-party ───────────────────────────────────────────────────────────────
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder

from features import extract_features, FEAT_DIM

# ══════════════════════════════════════════════════════════════════════════════
# ── CONFIGURATION  (edit these; everything else derives from them) ─────────────
# ══════════════════════════════════════════════════════════════════════════════

# ── Transport ─────────────────────────────────────────────────────────────────
TRANSPORT    = "udp"
SERIAL_PORT  = "COM3"
SERIAL_BAUD  = 115200

# ── Network ports ─────────────────────────────────────────────────────────────
IMU_UDP_PORT   = 5005
CAM_UDP_PORT   = 5006
LABEL_UDP_PORT = 5007

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_DIR = "./models"

# ── Gesture classes ────────────────────────────────────────────────────────────
LABELS: dict[int, str] = {
    1: "tap",
    2: "swipe",
    3: "double_tap",
}

LABEL_BGRS: dict[int, tuple] = {
    1: (50,  220,  50),    # green  — tap
    2: (50,  180, 255),    # orange — swipe
    3: (220,  50, 220),    # purple — double tap
}

# ── IMU pipeline ──────────────────────────────────────────────────────────────
SAMPLE_HZ       = 100
BUF_S           = 15
WINDOW_US       = 350_000
IMU_FMT         = "<Iqffffff"
IMU_SIZE        = struct.calcsize(IMU_FMT)

IMU_EXCESS_MS2  = 3.5
IMU_COOLDOWN_MS = 180

# ── Bootstrap / adaptation ────────────────────────────────────────────────────
RETRAIN_EVERY     = 1
MIN_PER_CLASS     = 3
GRAD_THRESHOLD    = 0.85
GRAD_FOLDS        = 3
CONFIDENCE_GATE   = 0.75
DRIFT_THRESHOLD   = 0.65
DRIFT_WINDOW      = 20
HAND_MISSING_TIMEOUT_S = 0.75

# Dashboard user selection. Press 1/2/3 in the OpenCV window to select user.
USER_IDS = {1: "User 1", 2: "User 2", 3: "User 3"}

# ══════════════════════════════════════════════════════════════════════════════
# ── GESTURE FSM THRESHOLDS  (45° downward-camera tuned)
# ──────────────────────────────────────────────────────────────────────────────
# Coordinate system for a ~45° camera pointing DOWN at desk
#   Image +x  → hand moves RIGHT
#   Image +y  → hand moves TOWARD table (DOWN in world)
#   MediaPipe z is depth from wrist; NOISY at this angle → ignored for tap
#
# All displacement values are in "palm units" (pu):
#   1 pu = wrist-to-midMCP distance in normalised image pixels.
#   For a hand that occupies ~40 % of frame height, 1 pu ≈ 0.15–0.20 px-norm.
# ══════════════════════════════════════════════════════════════════════════════

# ── Tap ───────────────────────────────────────────────────────────────────────
TAP_BASELINE_FRAMES   = 12    # hold still this many frames before taps are armed
                               # ~0.4 s at 30 fps — must reach 12 before any tap fires
TAP_MIN_DISPLACEMENT  = 0.09  # index tip must move ≥ 9 % of palm length from rest
                               # lower → more sensitive; raise if false fires persist
TAP_RESET_DISPLACEMENT= 0.04  # "returned to rest" when below this value
TAP_MAX_DISPLACEMENT  = 0.52  # reject overly large motions (whole hand sweep)
TAP_MIN_DURATION_S    = 0.04  # ignore sub-frame jitter (< 40 ms)
TAP_RETURN_TIME_S     = 0.65  # full tap stroke must complete within 650 ms
TAP_MAX_PALM_SPEED    = 0.80  # if whole palm is moving this fast, it's a swipe not a tap
TAP_MAX_PALM_MOVE     = 0.18  # palm must stay within 18 % of palm length during tap
TAP_RETURN_FRACTION   = 0.48  # fire once signal drops below 48 % of peak
TAP_FINGER_DOMINANCE  = 1.25  # index signal must be 1.25× median of other fingers
                               # (relaxed from 1.35 so it fires even when neighbours wiggle)
TAP_NOISE_MULT        = 3.2   # adaptive threshold = noise_floor × 3.2
                               # raise to 4-5 to suppress false fires on shaky hands
TAP_Z_WEIGHT          = 0.0   # ← KEY CHANGE: z is too noisy at 45° — ignore it entirely
                               # the y-axis alone cleanly captures the downward tap motion

# ── Swipe ─────────────────────────────────────────────────────────────────────
SWIPE_X_SPEED    = 0.32   # palm x-velocity (pu/s) required to arm swipe
                           # lower → fires easier; raise if random fidget triggers it
SWIPE_MIN_TRAVEL = 0.18   # palm must travel ≥ 18 % of palm length horizontally
SWIPE_DURATION_S = 0.08   # swipe must sustain for 80 ms (rejects flicks < 2 frames)
SWIPE_Y_X_RATIO  = 0.65   # vertical drift must be < 65 % of horizontal speed
                           # lower → stricter horizontal-only; raise for angled swipes

# ── Double tap ────────────────────────────────────────────────────────────────
DOUBLE_TAP_WINDOW_S = 0.48  # max gap between two taps to form a double-tap
COOLDOWN_S          = 0.22  # suppress further gestures for 220 ms after any fires
                             # pending second taps are allowed through after 140 ms

# ── MediaPipe ─────────────────────────────────────────────────────────────────
MP_MODEL_PATH = "hand_landmarker.task"
MP_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ── Dashboard layout ──────────────────────────────────────────────────────────
DASH_W, DASH_H = 1280, 620

# ── CAM header ────────────────────────────────────────────────────────────────
CAM_HEADER = "<IqHHHH"
HDR_SIZE   = struct.calcsize(CAM_HEADER)

# ── MediaPipe landmark indices ────────────────────────────────────────────────
_WRIST     = 0
_INDEX_MCP = 5;  _INDEX_TIP  = 8
_MID_MCP   = 9;  _MIDDLE_TIP = 12
_RING_MCP  = 13; _RING_TIP   = 16
_PINKY_MCP = 17; _PINKY_TIP  = 20
_CONNS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),(0,17)
]

# ══════════════════════════════════════════════════════════════════════════════
# ── SHARED STATE ──────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════
imu_lock  = threading.Lock()
imu_buf   = collections.deque(maxlen=int(SAMPLE_HZ * BUF_S))
cam_queue = collections.deque(maxlen=4)
stop_ev   = threading.Event()

_ntp_offset_us  = 0
_ntp_calibrated = False


def _laptop_now_us() -> int:
    return int(time.time() * 1_000_000) - _ntp_offset_us


class DoubleTapTracker:
    """Converts two consecutive TAP events (Phase 2) into DOUBLE_TAP."""

    def __init__(self, window_s: float):
        self.window_s = window_s
        self._last_tap_t = 0.0

    def reset(self):
        self._last_tap_t = 0.0

    def resolve(self, label: str, now: float) -> tuple[str, int]:
        label_norm = label.strip().lower()
        if label_norm != "tap":
            self._last_tap_t = 0.0
            return label.upper(), _label_id(label_norm, default=1)
        if self._last_tap_t and (now - self._last_tap_t) <= self.window_s:
            self._last_tap_t = 0.0
            return "DOUBLE_TAP", 3
        self._last_tap_t = now
        return "TAP", 1


def _label_id(label: str, default: int = 1) -> int:
    label_norm = label.strip().lower()
    return next((k for k, v in LABELS.items() if v.lower() == label_norm), default)


# ══════════════════════════════════════════════════════════════════════════════
# ── MEDIAPIPE SETUP ───────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _ensure_mp_model() -> str:
    if not Path(MP_MODEL_PATH).exists():
        print(f"[mp] Downloading {MP_MODEL_PATH} ...")
        urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
    return MP_MODEL_PATH


def _build_landmarker() -> mp_vision.HandLandmarker:
    """
    VIDEO mode maintains temporal state across frames — critical for the
    velocity-based FSM.  Tracking confidence 0.40 is intentionally lenient
    so landmarks survive brief occlusion at 45° (e.g. finger hides under palm).
    """
    opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MP_MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.42,
        min_tracking_confidence=0.40,
    )
    return mp_vision.HandLandmarker.create_from_options(opts)


# ══════════════════════════════════════════════════════════════════════════════
# ── LANDMARK HELPERS ──────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _palm_length(lm: list) -> float:
    """Wrist(0) → midMCP(9) in normalised image space — scale-invariant ruler."""
    dx = lm[_MID_MCP].x - lm[_WRIST].x
    dy = lm[_MID_MCP].y - lm[_WRIST].y
    return max(float(np.hypot(dx, dy)), 1e-6)


def _norm_lm(lm: list) -> list[tuple[float, float, float]]:
    """
    Return absolute (x, y, z) coords scaled by palm length.
    We intentionally keep the wrist offset visible so swipe's whole-hand
    translation is not erased.  The tap rule subtracts wrist internally.
    """
    pl = _palm_length(lm)
    return [
        (lm[i].x / pl, lm[i].y / pl, getattr(lm[i], "z", 0.0) / pl)
        for i in range(21)
    ]


def _draw_landmarks(frame: np.ndarray, lm: list, conn_col=(0, 200, 0)):
    h, w = frame.shape[:2]
    for a, b in _CONNS:
        p1 = (int(lm[a].x * w), int(lm[a].y * h))
        p2 = (int(lm[b].x * w), int(lm[b].y * h))
        cv2.line(frame, p1, p2, conn_col, 1)
    for pt in lm:
        cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 3, (0, 0, 200), -1)


# ══════════════════════════════════════════════════════════════════════════════
# ── GESTURE FSM ───────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

class GestureFSM:
    """
    Rule-based FSM for tap / swipe / double_tap at ~45° downward camera angle.

    ── Tap rule ───────────────────────────────────────────────────────────────
    Signal = | (index_tip_y – index_mcp_y) – baseline_y |
    i.e. how far the INDEX TIP has moved DOWN relative to its MCP compared
    to the learned rest pose.  z-component is dropped (TAP_Z_WEIGHT = 0.0)
    because at 45° the depth axis has high MediaPipe jitter.

    Armed when signal exceeds adaptive threshold AND palm is not translating
    (which would indicate a swipe).  Fires once signal returns toward rest.

    ── Swipe rule ─────────────────────────────────────────────────────────────
    Fires when the whole-palm x-velocity sustains above SWIPE_X_SPEED for at
    least SWIPE_DURATION_S AND total x-travel exceeds SWIPE_MIN_TRAVEL.
    Vertical drift is limited to SWIPE_Y_X_RATIO × horizontal velocity so that
    diagonal hand movements are not mis-classified.

    ── Double-tap rule ────────────────────────────────────────────────────────
    Purely temporal: if a second tap fires within DOUBLE_TAP_WINDOW_S of the
    first, the FSM upgrades the return value to label_id 3 (double_tap).
    """

    def __init__(self):
        self.last_fire_t  = 0.0
        self.last_tap_t   = 0.0
        self.pending_tap  = False

        # Tap state
        self._tap_armed         = False
        self._tap_peak_signal   = 0.0
        self._tap_peak_t        = 0.0
        self._tap_start_t       = None
        self._tap_wrist_xy0     = None
        self._tap_base_hist     = collections.deque(maxlen=30)  # longer = more stable
        self._tap_last_signal   = 0.0
        self._tap_last_other    = 0.0
        self._tap_last_thr      = TAP_MIN_DISPLACEMENT

        # Swipe state
        self._swipe_start_t    = None
        self._swipe_start_xy   = None
        self._swipe_dir        = 0

        # Frame history for velocity (norm coords + timestamps)
        self._lm_hist = collections.deque(maxlen=6)
        self._t_hist  = collections.deque(maxlen=6)

    # ── Velocity ──────────────────────────────────────────────────────────────
    def _vel(self) -> Optional[list[tuple[float, float, float]]]:
        """
        Smoothed finite difference across frames [-1] and [-3] (skip one).
        Skipping one frame halves high-frequency noise with < 2-frame lag.
        """
        if len(self._lm_hist) < 4:
            return None
        dt = self._t_hist[-1] - self._t_hist[-3]
        if dt < 1e-4:
            return None
        cur, prev = self._lm_hist[-1], self._lm_hist[-3]
        return [((cur[i][0] - prev[i][0]) / dt,
                 (cur[i][1] - prev[i][1]) / dt,
                 (cur[i][2] - prev[i][2]) / dt)
                for i in range(21)]

    def _palm_xy(self, nl) -> tuple[float, float]:
        return ((nl[_WRIST][0] + nl[_MID_MCP][0]) * 0.5,
                (nl[_WRIST][1] + nl[_MID_MCP][1]) * 0.5)

    def _palm_vel(self, vel) -> tuple[float, float]:
        return ((vel[_WRIST][0] + vel[_MID_MCP][0]) * 0.5,
                (vel[_WRIST][1] + vel[_MID_MCP][1]) * 0.5)

    # ── Tap signal helpers ────────────────────────────────────────────────────
    def _finger_y_disp(self, nl, tip_idx: int, base_idx: int) -> float:
        """
        Signed y-displacement of tip relative to its MCP.
        Positive = tip is LOWER in image (toward table) = tap direction.
        z is intentionally excluded (TAP_Z_WEIGHT = 0.0) because MediaPipe z
        is noisy at 45° and does not add reliable signal.
        """
        return nl[tip_idx][1] - nl[base_idx][1]

    def _tap_pose_vec(self, nl) -> np.ndarray:
        """
        4-element vector: [index_y, middle_y, ring_y, pinky_y].
        Each value is tip.y - mcp.y in palm units.
        The baseline is the median of the last 30 frames at rest.
        """
        return np.array([
            self._finger_y_disp(nl, _INDEX_TIP,  _INDEX_MCP),
            self._finger_y_disp(nl, _MIDDLE_TIP, _MID_MCP),
            self._finger_y_disp(nl, _RING_TIP,   _RING_MCP),
            self._finger_y_disp(nl, _PINKY_TIP,  _PINKY_MCP),
        ], dtype=float)

    def _tap_baseline(self) -> Optional[np.ndarray]:
        if len(self._tap_base_hist) < TAP_BASELINE_FRAMES:
            return None
        return np.median(np.stack(self._tap_base_hist), axis=0)

    def _tap_noise_floor(self, baseline: np.ndarray) -> float:
        """
        Per-session adaptive noise floor: median absolute deviation of the
        index-finger signal across baseline frames.
        Floor-clamped to 0.007 so we never set threshold below 7 % of a pu.
        """
        samples    = np.stack(self._tap_base_hist)
        idx_jitter = np.abs(samples[:, 0] - baseline[0])     # 1-D, y only
        return max(0.007, float(np.median(idx_jitter)))

    def _tap_signals(self, nl) -> tuple[float, float, float]:
        """
        Returns:
            index_signal   — how far index moved from rest (positive = toward table)
            other_signal   — median of middle/ring/pinky movements
            threshold      — current adaptive minimum to arm the tap
        """
        pose = self._tap_pose_vec(nl)
        baseline = self._tap_baseline()
        if baseline is None:
            # Still collecting baseline; feed this frame into it
            if not self._tap_armed:
                self._tap_base_hist.append(pose)
            return 0.0, 0.0, TAP_MIN_DISPLACEMENT

        # Absolute deviation from rest
        deltas = np.abs(pose - baseline)
        noise  = self._tap_noise_floor(baseline)
        thr    = max(TAP_MIN_DISPLACEMENT, noise * TAP_NOISE_MULT)
        return float(deltas[0]), float(np.median(deltas[1:])), thr

    # ── Main update ───────────────────────────────────────────────────────────
    def update(self, lm_raw: list, t: float) -> Optional[int]:
        nl = _norm_lm(lm_raw)
        self._lm_hist.append(nl)
        self._t_hist.append(t)
        vel = self._vel()

        # Normal cooldown, but allow a second tap through early enough to
        # form a double-tap before the window expires.
        if t - self.last_fire_t < COOLDOWN_S:
            if not self.pending_tap or (t - self.last_fire_t) < 0.14:
                return None

        # Swipe is checked first so a whole-hand lateral motion is not
        # accidentally parsed as a tap (which also runs on the index finger).
        result = (self._check_swipe(nl, vel, t)
                  or self._check_tap(nl, vel, t))

        if result is None:
            # Let pending tap expire if double-tap window has closed
            if self.pending_tap and (t - self.last_tap_t) > DOUBLE_TAP_WINDOW_S:
                self.pending_tap = False
            return None

        self.last_fire_t = t
        self._reset_motion_states()

        if result == 1:   # primitive tap
            if self.pending_tap and (t - self.last_tap_t) < DOUBLE_TAP_WINDOW_S:
                self.pending_tap = False
                return 3   # → double_tap
            self.pending_tap = True
            self.last_tap_t  = t
            return 1

        self.pending_tap = False
        return result

    # ── Tap check ─────────────────────────────────────────────────────────────
    def _check_tap(self, nl, vel, t) -> Optional[int]:
        signal, other_signal, threshold = self._tap_signals(nl)
        self._tap_last_signal = signal
        self._tap_last_other  = other_signal
        self._tap_last_thr    = threshold

        # Palm speed (whole-hand translation velocity)
        palm_speed = 0.0
        if vel:
            pvx, pvy   = self._palm_vel(vel)
            palm_speed = float(np.hypot(pvx, pvy))

        if self._tap_baseline() is None:
            return None   # still warming up

        if not self._tap_armed:
            # Arm when:
            #  (a) palm is not flying (not a swipe)
            #  (b) index signal crosses adaptive threshold
            #  (c) index dominates other fingers
            good_palm   = palm_speed < TAP_MAX_PALM_SPEED
            good_index  = signal >= threshold
            good_dom    = signal >= max(other_signal * TAP_FINGER_DOMINANCE, threshold)

            if good_palm and good_index and good_dom:
                self._tap_armed       = True
                self._tap_peak_signal = signal
                self._tap_peak_t      = t
                self._tap_start_t     = t
                self._tap_wrist_xy0   = self._palm_xy(nl)
            elif palm_speed < TAP_MAX_PALM_SPEED * 0.30 and signal < threshold * 0.55:
                # Hand is quiet and below threshold → update baseline
                self._tap_base_hist.append(self._tap_pose_vec(nl))
            return None

        # ── Armed: track peak and wait for return ─────────────────────────
        palm_x, palm_y   = self._palm_xy(nl)
        start_x, start_y = self._tap_wrist_xy0
        palm_move        = float(np.hypot(palm_x - start_x, palm_y - start_y))
        age              = t - self._tap_start_t

        if signal > self._tap_peak_signal:
            self._tap_peak_signal = signal
            self._tap_peak_t      = t

        # Abort conditions
        if palm_move > TAP_MAX_PALM_MOVE or self._tap_peak_signal > TAP_MAX_DISPLACEMENT:
            self._reset_tap()
            return None

        # Fire conditions
        enough_drop   = self._tap_peak_signal >= threshold
        enough_time   = age >= TAP_MIN_DURATION_S
        # "Return" = signal has dropped below a fraction of its own peak
        # OR dropped below the reset-displacement absolute floor
        has_returned  = (
            signal <= max(TAP_RESET_DISPLACEMENT, threshold * TAP_RETURN_FRACTION)
            or signal <= self._tap_peak_signal * TAP_RETURN_FRACTION
        )

        if enough_drop and enough_time and has_returned and t > self._tap_peak_t:
            self._reset_tap()
            return 1

        if age > TAP_RETURN_TIME_S:
            self._reset_tap()
        return None

    def _reset_tap(self):
        self._tap_armed       = False
        self._tap_peak_signal = 0.0
        self._tap_peak_t      = 0.0
        self._tap_start_t     = None
        self._tap_wrist_xy0   = None

    # ── Swipe check ───────────────────────────────────────────────────────────
    def _check_swipe(self, nl, vel, t) -> Optional[int]:
        if vel is None:
            return None

        vx, vy     = self._palm_vel(vel)
        abs_vx     = abs(vx)
        abs_vy     = abs(vy)
        palm_x, _  = self._palm_xy(nl)

        # Gate: must be primarily horizontal and fast enough
        if abs_vx < SWIPE_X_SPEED or abs_vy > abs_vx * SWIPE_Y_X_RATIO:
            self._swipe_start_t  = None
            self._swipe_start_xy = None
            self._swipe_dir      = 0
            return None

        direction = 1 if vx > 0 else -1

        if self._swipe_start_t is None:
            self._swipe_start_t  = t
            self._swipe_start_xy = (palm_x, self._palm_xy(nl)[1])
            self._swipe_dir      = direction
            return None

        # Direction reversal → restart swipe tracking
        if direction != self._swipe_dir:
            self._swipe_start_t  = t
            self._swipe_start_xy = (palm_x, self._palm_xy(nl)[1])
            self._swipe_dir      = direction
            return None

        start_x, start_y    = self._swipe_start_xy
        curr_y              = self._palm_xy(nl)[1]
        dx                  = palm_x - start_x
        dy                  = curr_y - start_y
        enough_time         = (t - self._swipe_start_t) >= SWIPE_DURATION_S
        enough_travel       = abs(dx) >= SWIPE_MIN_TRAVEL
        mostly_horizontal   = abs(dy) <= max(0.09, abs(dx) * SWIPE_Y_X_RATIO)

        if enough_time and enough_travel and mostly_horizontal:
            self._swipe_start_t  = None
            self._swipe_start_xy = None
            self._swipe_dir      = 0
            return 2

        return None

    def _reset_motion_states(self):
        self._reset_tap()
        self._swipe_start_t  = None
        self._swipe_start_xy = None
        self._swipe_dir      = 0

    # ── Debug strings for camera overlay ──────────────────────────────────────
    def debug_strings(self) -> list[str]:
        lines = []
        vel = self._vel()
        if vel:
            pvx, pvy = self._palm_vel(vel)
            lines.append(f"palmVX={pvx:+.2f} VY={pvy:+.2f} | tapSig={self._tap_last_signal:.3f}")
        st   = "ARMED" if self._tap_armed else "idle"
        base = len(self._tap_base_hist)
        armed_ok = base >= TAP_BASELINE_FRAMES
        lines.append(
            f"tap:{st}  sig={self._tap_last_signal:.3f} "
            f"oth={self._tap_last_other:.3f}  "
            f"thr={self._tap_last_thr:.3f}  "
            f"base={base}{'OK' if armed_ok else '..'}"
        )
        lines.append(f"swipe_active={self._swipe_start_t is not None}")
        return lines


# ══════════════════════════════════════════════════════════════════════════════
# ── FOUNDATION MODEL LOADER ───────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _load_foundation():
    path = os.path.join(MODEL_DIR, "foundation_model.pkl")
    if not os.path.exists(path):
        print("[model] No foundation model found — starting from scratch (Phase 1).")
        return None, None, None, None, None
    with open(path, "rb") as f:
        d = pickle.load(f)
    si = d.get("selected_indices")
    print(f"[model] Loaded: classes={d['classes']}  "
          f"CV={d['cv_mean']:.2f}±{d['cv_std']:.2f}  "
          f"n={d['n_samples']}  "
          f"features={'all' if si is None else len(si)}")
    return d["scaler"], d["clf"], d["le"], d, si


# ══════════════════════════════════════════════════════════════════════════════
# ── BOOTSTRAP STATE ───────────────────────────────────────────════════════════
# ══════════════════════════════════════════════════════════════════════════════

class BootstrapState:
    """Online adaptation: Phase 1 vision-teacher → Phase 2 IMU-only inference."""

    def __init__(self, scaler, clf, le, meta, selected_indices):
        self.selected_indices = selected_indices
        self._lock = threading.Lock()

        try:
            bX = np.load(os.path.join(MODEL_DIR, "foundation_X.npy"), allow_pickle=True)
            bY = np.load(os.path.join(MODEL_DIR, "foundation_y.npy"), allow_pickle=True)
            if selected_indices is not None:
                bX = bX[:, selected_indices]
            self.base_X = bX
            self.base_y = np.array([str(s).lower() for s in bY])
        except Exception:
            self.base_X = self.base_y = None

        self.scaler = scaler
        self.clf    = clf
        self.le     = le

        self.online_X: list[np.ndarray] = []
        self.online_y: list[str]        = []
        self.online_user: list[int]      = []

        self.active_user_id = 1
        self.phase          = 1
        self.cv_history:    list[dict] = []
        self.user_acc_history: list[dict] = []
        self.drift_buf      = collections.deque(maxlen=DRIFT_WINDOW)
        self.total_labeled  = 0
        self._retrain_ctr   = 0
        self._is_retraining = False
        self._retrain_pending = False
        self._training_status = "waiting for labels"
        self._last_pred     = ""
        self._last_conf     = 0.0

    @property
    def n_per_class(self) -> dict:
        from collections import Counter
        return dict(Counter(self.online_y))

    @property
    def active_user_name(self) -> str:
        return USER_IDS.get(self.active_user_id, f"User {self.active_user_id}")

    def set_active_user(self, user_id: int):
        if user_id not in USER_IDS:
            return
        with self._lock:
            if self.active_user_id != user_id:
                self.active_user_id = user_id
                self.drift_buf.clear()
        print(f"[user] Active user → {self.active_user_name}")

    def n_per_class_for_user(self, user_id: int | None = None) -> dict:
        from collections import Counter
        uid = self.active_user_id if user_id is None else user_id
        with self._lock:
            labels = [y for y, u in zip(self.online_y, self.online_user) if u == uid]
        return dict(Counter(labels))

    def has_classifier(self) -> bool:
        return self.clf is not None and self.scaler is not None

    def _apply_selection(self, feat: np.ndarray) -> np.ndarray:
        if self.selected_indices is not None:
            return feat[self.selected_indices]
        return feat

    def add_sample(self, raw_feat: np.ndarray, label_str: str,
                   source: str, user_id: int | None = None):
        sel = self._apply_selection(raw_feat)
        uid = self.active_user_id if user_id is None else user_id
        with self._lock:
            self.online_X.append(sel)
            self.online_y.append(label_str.strip().lower())
            self.online_user.append(uid)
            self.total_labeled += 1
            self._retrain_ctr  += 1
        print(f"[label] {label_str:12s}  user={USER_IDS.get(uid, uid)}  "
              f"n={self.total_labeled}  src={source}")
        if self._retrain_ctr >= RETRAIN_EVERY:
            self._retrain_ctr = 0
            self._schedule_retrain()

    def _schedule_retrain(self):
        with self._lock:
            if self._is_retraining:
                self._retrain_pending = True
                self._training_status = "queued next retrain"
                return
            self._is_retraining = True
            self._training_status = "training..."
        threading.Thread(target=self._retrain, daemon=True).start()

    def _score_model(self, scaler, clf, le, X_arr: np.ndarray,
                     y_arr: np.ndarray) -> float | None:
        if scaler is None or clf is None or le is None or len(y_arr) == 0:
            return None
        try:
            Xs = scaler.transform(X_arr)
            raw = clf.predict(Xs)
            pred = np.array([
                str(v).lower() for v in le.inverse_transform(raw)
            ])
            return float(np.mean(pred == y_arr))
        except Exception:
            return None

    def _user_online_arrays(self, user_id: int) -> tuple[np.ndarray | None, np.ndarray]:
        idx = [i for i, u in enumerate(self.online_user) if u == user_id]
        if not idx:
            return None, np.array([], dtype=str)
        return np.stack([self.online_X[i] for i in idx]), np.array(
            [self.online_y[i] for i in idx], dtype=str
        )

    def _retrain(self):
        while True:
            try:
                self._retrain_once()
            except Exception as e:
                with self._lock:
                    self._training_status = f"train error: {e}"
                print(f"[train] error: {e}")

            with self._lock:
                if self._retrain_pending:
                    self._retrain_pending = False
                    self._training_status = "training..."
                    continue
                self._is_retraining = False
                break

    def _retrain_once(self):
        from collections import Counter

        with self._lock:
            npc = dict(Counter(self.online_y))
            if len(npc) < 2:
                self._training_status = "need at least 2 classes"
                return
            min_count = min(npc.values())
            if min_count < MIN_PER_CLASS:
                self._training_status = f"need >= {MIN_PER_CLASS}/class"
                return

            active_uid = self.active_user_id
            online_y_arr = np.array(self.online_y, dtype=str)
            online_X_arr = np.stack(self.online_X)
            online_users = np.array(self.online_user, dtype=int)
            base_X = None if self.base_X is None else self.base_X.copy()
            base_y = None if self.base_y is None else self.base_y.copy()
            old_scaler, old_clf, old_le = self.scaler, self.clf, self.le

        user_idx = np.where(online_users == active_uid)[0]
        user_X = online_X_arr[user_idx] if len(user_idx) else None
        user_y = online_y_arr[user_idx] if len(user_idx) else np.array([], dtype=str)
        pre_acc = (
            self._score_model(old_scaler, old_clf, old_le, user_X, user_y)
            if user_X is not None else None
        )

        if base_X is not None and base_X.shape[1] == online_X_arr.shape[1]:
            known = set(online_y_arr)
            mask = np.array([str(s).lower() in known for s in base_y])
            if mask.any():
                X_all = np.vstack([base_X[mask], online_X_arr])
                y_all = np.concatenate([base_y[mask], online_y_arr])
            else:
                X_all, y_all = online_X_arr, online_y_arr
        elif base_X is not None:
            print(f"[train] Skipping foundation data: feature dim "
                  f"{base_X.shape[1]} != online dim {online_X_arr.shape[1]}")
            X_all, y_all = online_X_arr, online_y_arr
        else:
            X_all, y_all = online_X_arr, online_y_arr

        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_all)
        new_le = LabelEncoder()
        y_enc = new_le.fit_transform(y_all)
        folds = min(GRAD_FOLDS, min(Counter(y_all).values()))

        clf_cv = LogisticRegression(max_iter=300, class_weight="balanced",
                                    random_state=42)
        try:
            scores = cross_val_score(
                clf_cv, Xs, y_enc,
                cv=StratifiedKFold(folds, shuffle=True, random_state=42),
                scoring="accuracy")
            cv_mean = float(scores.mean())
        except Exception as e:
            with self._lock:
                self._training_status = f"CV failed: {e}"
            print(f"[train] CV failed: {e}")
            return

        clf = LogisticRegression(max_iter=300, class_weight="balanced",
                                 random_state=42)
        clf.fit(Xs, y_enc)
        post_acc = (
            self._score_model(scaler, clf, new_le, user_X, user_y)
            if user_X is not None else None
        )

        rec = {"n": len(y_all), "n_online": len(online_y_arr),
               "cv_score": cv_mean, "ready": cv_mean >= GRAD_THRESHOLD,
               **{f"n_{k}": v for k, v in Counter(online_y_arr).items()}}
        user_rec = {
            "user_id": active_uid,
            "user_name": USER_IDS.get(active_uid, f"User {active_uid}"),
            "n_user": int(len(user_y)),
            "pre_acc": pre_acc,
            "post_acc": post_acc,
            "cv_score": cv_mean,
        }

        with self._lock:
            self.scaler, self.clf, self.le = scaler, clf, new_le
            self.cv_history.append(rec)
            self.user_acc_history.append(user_rec)
            self._training_status = f"trained CV={cv_mean:.3f}"

        pre_s = "n/a" if pre_acc is None else f"{pre_acc:.3f}"
        post_s = "n/a" if post_acc is None else f"{post_acc:.3f}"
        print(f"[train] 3-fold CV={cv_mean:.3f}  "
              f"{user_rec['user_name']} acc {pre_s}->{post_s}  "
              f"counts={npc}")

    def predict(self, raw_feat: np.ndarray) -> tuple[Optional[str], float]:
        if self.clf is None or self.scaler is None:
            return None, 0.0
        with self._lock:
            sel  = self._apply_selection(raw_feat)
            Xs   = self.scaler.transform(sel.reshape(1, -1))
            prob = self.clf.predict_proba(Xs)[0]
        conf     = float(prob.max())
        raw_code = self.clf.classes_[prob.argmax()]
        try:
            label = str(self.le.inverse_transform([raw_code])[0]).upper()
        except Exception:
            label = "UNKNOWN"
        self.drift_buf.append(conf)
        self._last_pred = label
        self._last_conf = conf
        return label, conf

    def check_drift(self) -> bool:
        if len(self.drift_buf) < DRIFT_WINDOW:
            return False
        rolling = float(np.mean(list(self.drift_buf)))
        if rolling < DRIFT_THRESHOLD:
            self.drift_buf.clear()
            print(f"[drift] Rolling conf={rolling:.2f} — low-confidence warning")
            return True
        return False

    def export_results(self, root: str = "results_performance") -> str:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(root) / stamp
        out_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            cv_rows = [dict(r) for r in self.cv_history]
            acc_rows = [dict(r) for r in self.user_acc_history]
            labels = list(self.online_y)
            users = list(self.online_user)
            status = self._training_status

        self._write_csv(out_dir / "cv_history.csv", cv_rows)
        self._write_csv(out_dir / "user_accuracy.csv", acc_rows)

        summary = {
            "total_labels": len(labels),
            "retrains": len(cv_rows),
            "training_status": status,
            "users": {},
        }
        for uid, name in USER_IDS.items():
            counts = {}
            for label, label_uid in zip(labels, users):
                if label_uid == uid:
                    counts[label] = counts.get(label, 0) + 1
            user_recs = [r for r in acc_rows if r.get("user_id") == uid]
            summary["users"][name] = {
                "label_counts": counts,
                "latest_pre_acc": user_recs[-1].get("pre_acc") if user_recs else None,
                "latest_post_acc": user_recs[-1].get("post_acc") if user_recs else None,
                "latest_cv": user_recs[-1].get("cv_score") if user_recs else None,
            }

        with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        if cv_rows:
            self._save_metric_plot(
                out_dir / "cv_history.png",
                "3-fold CV Accuracy",
                [r.get("cv_score") for r in cv_rows],
                (80, 160, 255),
            )

        for uid, name in USER_IDS.items():
            recs = [r for r in acc_rows if r.get("user_id") == uid]
            if not recs:
                continue
            safe_name = name.lower().replace(" ", "_")
            self._save_user_plot(out_dir / f"{safe_name}_accuracy.png", name, recs)

        print(f"[export] Results saved to {out_dir}")
        return str(out_dir)

    def _write_csv(self, path: Path, rows: list[dict]):
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        fields = sorted({k for row in rows for k in row.keys()})
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _save_metric_plot(self, path: Path, title: str,
                          values: list, color: tuple[int, int, int]):
        img = np.full((360, 720, 3), 18, np.uint8)
        cv2.putText(img, title, (24, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (220, 220, 220), 2)
        self._draw_plot_axes(img, 70, 60, 610, 250)
        vals = [None if v is None else float(v) for v in values]
        self._draw_series(img, vals, 70, 60, 610, 250, color, 2)
        if vals and vals[-1] is not None:
            cv2.putText(img, f"latest: {vals[-1]:.3f}", (500, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        cv2.imwrite(str(path), img)

    def _save_user_plot(self, path: Path, user_name: str, recs: list[dict]):
        img = np.full((420, 760, 3), 18, np.uint8)
        title = f"{user_name}: Accuracy Before vs After Fine-tune"
        cv2.putText(img, title, (24, 36), cv2.FONT_HERSHEY_SIMPLEX,
                    0.72, (220, 220, 220), 2)
        self._draw_plot_axes(img, 70, 70, 630, 270)
        pre = [r.get("pre_acc") for r in recs]
        post = [r.get("post_acc") for r in recs]
        cv = [r.get("cv_score") for r in recs]
        self._draw_series(img, pre, 70, 70, 630, 270, (80, 140, 255), 1)
        self._draw_series(img, post, 70, 70, 630, 270, (80, 230, 120), 2)
        self._draw_series(img, cv, 70, 70, 630, 270, (220, 180, 80), 1)
        cv2.putText(img, "blue=pre  green=post  yellow=3-fold CV",
                    (90, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)
        last = recs[-1]
        pre_s = "--" if last.get("pre_acc") is None else f"{last['pre_acc']:.0%}"
        post_s = "--" if last.get("post_acc") is None else f"{last['post_acc']:.0%}"
        cv_s = "--" if last.get("cv_score") is None else f"{last['cv_score']:.0%}"
        cv2.putText(img, f"latest pre={pre_s} post={post_s} CV={cv_s} n={last.get('n_user', 0)}",
                    (90, 405), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imwrite(str(path), img)

    def _draw_plot_axes(self, img, x, y, w, h):
        cv2.rectangle(img, (x, y), (x + w, y + h), (55, 55, 55), 1)
        for val in [0.0, 0.5, 0.85, 1.0]:
            yy = y + int((1.0 - val) * h)
            col = (45, 45, 45) if val != 0.85 else (70, 120, 70)
            cv2.line(img, (x, yy), (x + w, yy), col, 1)
            cv2.putText(img, f"{val:.2f}", (18, yy + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1)

    def _draw_series(self, img, values, x, y, w, h, color, thickness):
        pts = []
        denom = max(1, len(values) - 1)
        for i, val in enumerate(values):
            if val is None:
                continue
            val = max(0.0, min(1.0, float(val)))
            px = x + int(i / denom * w)
            py = y + int((1.0 - val) * h)
            pts.append([px, py])
        if len(pts) >= 2:
            cv2.polylines(img, [np.array(pts, np.int32).reshape(-1, 1, 2)],
                          False, color, thickness)
        for p in pts[-1:]:
            cv2.circle(img, tuple(p), 4, color, -1)


# ══════════════════════════════════════════════════════════════════════════════
# ── IMU BUFFER HELPERS ────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _imu_window(center_us: int) -> Optional[list]:
    lo, hi = center_us - WINDOW_US, center_us + WINDOW_US
    with imu_lock:
        win = [(ts, ax, ay, az, gx, gy, gz)
               for (ts, ax, ay, az, gx, gy, gz) in imu_buf
               if lo <= ts <= hi]
    return win if len(win) >= 5 else None


# ══════════════════════════════════════════════════════════════════════════════
# ── I/O THREADS ───────────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def _imu_udp_thread():
    global _ntp_offset_us, _ntp_calibrated
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", IMU_UDP_PORT))
    sock.settimeout(1.0)
    print(f"[IMU-UDP] Listening :{IMU_UDP_PORT}")
    while not stop_ev.is_set():
        try:
            data, _ = sock.recvfrom(256)
            if len(data) != IMU_SIZE:
                continue
            _, ts_us, ax, ay, az, gx, gy, gz = struct.unpack(IMU_FMT, data)
            if not _ntp_calibrated:
                _ntp_offset_us  = int(time.time() * 1e6) - ts_us
                _ntp_calibrated = True
                print(f"[NTP] Offset={_ntp_offset_us/1e6:+.3f}s")
            with imu_lock:
                imu_buf.append((ts_us, ax, ay, az, gx, gy, gz))
        except socket.timeout:
            pass
    sock.close()


def _imu_serial_thread():
    global _ntp_offset_us, _ntp_calibrated
    import serial
    try:
        ser = serial.Serial(SERIAL_PORT, SERIAL_BAUD, timeout=1)
    except Exception as e:
        print(f"[SERIAL] Cannot open {SERIAL_PORT}: {e}")
        stop_ev.set()
        return
    time.sleep(2.0)
    print(f"[SERIAL] Opened {SERIAL_PORT}")
    while not stop_ev.is_set():
        try:
            line  = ser.readline().decode("utf-8", errors="ignore").strip()
            parts = line.split(",")
            if len(parts) != 8:
                continue
            ts_us = int(parts[1])
            ax, ay, az = float(parts[2]), float(parts[3]), float(parts[4])
            gx, gy, gz = float(parts[5]), float(parts[6]), float(parts[7])
            if not _ntp_calibrated:
                _ntp_offset_us  = int(time.time() * 1e6) - ts_us
                _ntp_calibrated = True
                print(f"[NTP] Offset={_ntp_offset_us/1e6:+.3f}s")
            with imu_lock:
                imu_buf.append((ts_us, ax, ay, az, gx, gy, gz))
        except Exception:
            pass
    ser.close()


def _cam_udp_thread():
    """Reassembles chunked JPEG frames → pushes (bgr, ts_us) to cam_queue."""
    sock    = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", CAM_UDP_PORT))
    sock.settimeout(0.05)
    partial = {}
    print(f"[CAM-UDP] Listening :{CAM_UDP_PORT}")
    while not stop_ev.is_set():
        for _ in range(80):
            try:
                data, _ = sock.recvfrom(2048)
            except socket.timeout:
                break
            if len(data) < HDR_SIZE:
                continue
            fid, ts, ci, total_c, csz, _ = struct.unpack(CAM_HEADER, data[:HDR_SIZE])
            chunk = data[HDR_SIZE: HDR_SIZE + csz]
            if fid not in partial:
                partial[fid] = {"ts": ts, "total": total_c, "chunks": {}}
            partial[fid]["chunks"][ci] = chunk
            if len(partial[fid]["chunks"]) == partial[fid]["total"]:
                jpeg = b"".join(partial[fid]["chunks"][i]
                                for i in range(partial[fid]["total"]))
                arr  = np.frombuffer(jpeg, np.uint8)
                dec  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if dec is not None:
                    cam_queue.append((cv2.flip(dec, -1), partial[fid]["ts"]))
                del partial[fid]
            stale = [k for k in list(partial) if fid - k > 60]
            for k in stale:
                del partial[k]
    sock.close()


def _external_label_thread(state: BootstrapState):
    """Receives labels from cam_emulator.py (port 5007) as fallback."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", LABEL_UDP_PORT))
    sock.settimeout(1.0)
    print(f"[LABEL-UDP] Listening :{LABEL_UDP_PORT}")
    while not stop_ev.is_set():
        try:
            data, _ = sock.recvfrom(512)
            msg      = json.loads(data.decode())
            label_id = int(msg["label"])
            ts_us    = int(msg.get("ts_us", int(time.time() * 1e6) - _ntp_offset_us))
            source   = str(msg.get("source", "external"))
            label_str = LABELS.get(label_id)
            if label_str is None:
                continue
            win = _imu_window(ts_us)
            if win and len(win) >= 5:
                feat = extract_features(win)
                state.add_sample(feat, label_str, source)
        except socket.timeout:
            pass
        except Exception as e:
            print(f"[LABEL-UDP] {e}")
    sock.close()


# ══════════════════════════════════════════════════════════════════════════════
# ── DASHBOARD ─────────────────────────────────────────════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

_CAM_X,  _CAM_Y,  _CAM_W,  _CAM_H  =   0,  60, 360, 340
_ACC_X,  _ACC_Y,  _ACC_W,  _ACC_H  = 368,  60, 460, 165
_GYR_X,  _GYR_Y,  _GYR_W,  _GYR_H = 368, 232, 460, 165
_INF_X,  _INF_Y,  _INF_W,  _INF_H  = 836,  60, 444, 340
_STRIP_Y0, _STRIP_H                 = 400,  60
_FLASH_Y0, _FLASH_H                 = 460, 160

PHASE1_COL = (220, 130,  50)
PHASE2_COL = ( 50, 220,  50)


class Dashboard:

    def __init__(self):
        self._flash_t    = 0.0
        self._flash_lbl  = ""
        self._flash_col  = (200, 200, 200)
        self._flash_conf = 0.0
        self._banner_t   = 0.0
        self._banner_new = 1
        self._last_phase = -1

    def gesture_flash(self, label: str, conf: float, label_id: int):
        self._flash_t    = time.time()
        self._flash_lbl  = label
        self._flash_conf = conf
        self._flash_col  = LABEL_BGRS.get(label_id, (200, 200, 200))

    def update(self, state: BootstrapState,
               imu_recent: list,
               last_trigger_t: float,
               cam_frame: Optional[np.ndarray]):

        if state.phase != self._last_phase:
            self._banner_t   = time.time()
            self._banner_new = state.phase
            self._last_phase = state.phase

        canvas = np.full((DASH_H, DASH_W, 3), 14, np.uint8)
        self._draw_header(canvas, state)
        self._draw_camera(canvas, cam_frame, state)
        self._draw_graphs(canvas, imu_recent)
        self._draw_info_panel(canvas, state, last_trigger_t)
        self._draw_strip(canvas, state, last_trigger_t)
        self._draw_flash(canvas)
        self._draw_phase_banner(canvas)
        cv2.imshow("OASIS", canvas)

    def _draw_header(self, img, state):
        cv2.rectangle(img, (0, 0), (DASH_W, 60), (20, 20, 20), -1)
        ph_col = PHASE2_COL if state.phase == 2 else PHASE1_COL
        ph_txt = "IMU-ONLY" if state.phase == 2 else "BOOTSTRAPPING"
        cv2.putText(img, f"OASIS  PHASE {state.phase}: {ph_txt}",
                    (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, ph_col, 2)
        npc = "  ".join(f"{k}:{v}" for k, v in state.n_per_class_for_user().items())
        cv2.putText(img, f"{state.active_user_name}  n={sum(state.n_per_class_for_user().values())}  {npc}",
                    (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
        cv2.putText(img, "keys: 1/2/3 user, S save",
                    (860, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (95, 95, 95), 1)
        self._draw_sparkline(img, state, x0=480, y0=6, w=350, h=50)

    def _draw_sparkline(self, img, state, x0, y0, w, h):
        if not state.cv_history:
            cv2.putText(img, "CV: waiting...", (x0, y0 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (70, 70, 70), 1)
            return
        last_cv = state.cv_history[-1]["cv_score"]
        cv_col  = PHASE2_COL if last_cv >= GRAD_THRESHOLD else PHASE1_COL
        cv2.putText(img, f"CV {last_cv:.3f} / {GRAD_THRESHOLD:.2f}",
                    (x0, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, cv_col, 1)
        pts_raw = state.cv_history[-60:]
        sy0 = y0 + 22
        sh  = h - 22
        yth = sy0 + int((1.0 - GRAD_THRESHOLD) * sh)
        cv2.line(img, (x0, yth), (x0 + w, yth), (55, 55, 55), 1)
        if len(pts_raw) == 1:
            py = sy0 + int((1.0 - pts_raw[0]["cv_score"]) * sh)
            py = max(sy0, min(sy0 + sh - 1, py))
            cv2.circle(img, (x0 + w - 4, py), 3, cv_col, -1)
            return
        pts = []
        for i, rec in enumerate(pts_raw):
            px = x0 + int(i / (len(pts_raw) - 1) * w)
            py = sy0 + int((1.0 - rec["cv_score"]) * sh)
            py = max(sy0, min(sy0 + sh - 1, py))
            pts.append([px, py])
            if rec.get("ready"):
                cv2.line(img, (px, sy0), (px, sy0 + sh), PHASE2_COL, 1)
        cv2.polylines(img,
                      [np.array(pts, np.int32).reshape(-1, 1, 2)],
                      False, cv_col, 1)

    def _draw_camera(self, img, cam_frame, state):
        panel = np.full((_CAM_H, _CAM_W, 3), 18, np.uint8)
        if cam_frame is not None:
            panel = cv2.resize(cam_frame, (_CAM_W, _CAM_H))
        else:
            cv2.putText(panel, "NO CAMERA", (_CAM_W // 2 - 60, _CAM_H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)
        bord_col = PHASE2_COL if state.phase == 2 else PHASE1_COL
        cv2.rectangle(panel, (0, 0), (_CAM_W - 1, _CAM_H - 1), bord_col, 2)
        img[_CAM_Y:_CAM_Y + _CAM_H, _CAM_X:_CAM_X + _CAM_W] = panel

    def _draw_graphs(self, img, imu_recent):
        if not imu_recent:
            return
        acc = [(d[1], d[2], d[3]) for d in imu_recent]
        gyr = [(d[4], d[5], d[6]) for d in imu_recent]
        img[_ACC_Y:_ACC_Y+_ACC_H, _ACC_X:_ACC_X+_ACC_W] = \
            self._graph(acc, "Accel (m/s^2)", (-25, 25),
                        [(80,80,255),(80,255,80),(255,80,80)])
        img[_GYR_Y:_GYR_Y+_GYR_H, _GYR_X:_GYR_X+_GYR_W] = \
            self._graph(gyr, "Gyro (rad/s)", (-8, 8),
                        [(255,140,60),(60,200,255),(220,60,220)])

    def _graph(self, data, title, y_range, colors):
        h, w = _ACC_H, _ACC_W
        img  = np.full((h, w, 3), 18, np.uint8)
        mid  = h // 2
        cv2.line(img, (0, mid), (w, mid), (38, 38, 38), 1)
        cv2.putText(img, title, (8, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120,120,120), 1)
        n = len(data)
        if n < 2:
            cv2.rectangle(img, (0,0),(w-1,h-1),(50,50,50),1)
            return img
        rng   = max(abs(y_range[0]), abs(y_range[1]), 0.01)
        scale = (h / 2) / rng
        for ci, col in enumerate(colors):
            pts = []
            for xi, row in enumerate(data):
                v  = row[ci] if ci < len(row) else 0.0
                y  = int(mid - v * scale)
                y  = max(2, min(h - 2, y))
                px = int(xi / (n - 1) * (w - 1))
                pts.append([px, y])
            cv2.polylines(img,
                          [np.array(pts, np.int32).reshape(-1, 1, 2)],
                          False, col, 1)
        cv2.rectangle(img, (0,0),(w-1,h-1),(50,50,50),1)
        return img

    def _draw_info_panel(self, img, state, last_trigger_t):
        x0, y0, w, h = _INF_X, _INF_Y, _INF_W, _INF_H
        cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), (22, 22, 22), -1)
        cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), (45, 45, 45), 1)

        if state._last_pred:
            lid  = next((k for k, v in LABELS.items()
                         if v.upper() == state._last_pred.upper()), 1)
            pcol = LABEL_BGRS.get(lid, (200, 200, 200))
            cv2.putText(img, state._last_pred, (x0+12, y0+44),
                        cv2.FONT_HERSHEY_DUPLEX, 1.1, pcol, 2)
            cv2.putText(img, f"{state._last_conf:.0%}", (x0+12, y0+72),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        tuple(int(c * 0.6) for c in pcol), 1)

        if state.drift_buf:
            drift_val = float(np.mean(list(state.drift_buf)))
            bar_w = int(w * 0.85 * min(1.0, drift_val))
            bar_c = (50, 220, 50) if drift_val > 0.75 else (30, 30, 200)
            cv2.rectangle(img, (x0+12, y0+90), (x0+12+bar_w, y0+106), bar_c, -1)
            cv2.rectangle(img, (x0+12, y0+90),
                          (x0+int(w*0.85)+12, y0+106), (55,55,55), 1)
            cv2.putText(img, f"rolling conf {drift_val:.2f}",
                        (x0+12, y0+120), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (90,90,90), 1)

        y_cnt = y0 + 145
        cv2.putText(img, f"{state.active_user_name} labels", (x0+12, y_cnt),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60,60,60), 1)
        user_counts = state.n_per_class_for_user()
        for label_id, name in LABELS.items():
            y_cnt += 22
            n   = user_counts.get(name.lower(), 0)
            col = LABEL_BGRS.get(label_id, (120,120,120))
            bar = int((w-24) * min(1.0, n / max(1, MIN_PER_CLASS * 2)))
            cv2.rectangle(img, (x0+12, y_cnt-10), (x0+12+bar, y_cnt+2), col, -1)
            cv2.putText(img, f"{name}: {n}", (x0+12, y_cnt+2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                        tuple(int(c * 0.9) for c in col), 1)

        self._draw_user_accuracy(img, state, x0 + 12, y0 + 222, w - 24, 58)

        y_ph = y0 + h - 44
        ph_desc = (
            ["Phase 1: vision labels IMU windows",
             "Phase 2: no hand markers, IMU-only"]
            if state.phase == 1 else
            ["Phase 2: IMU-only inference active",
             f"Conf gate: {CONFIDENCE_GATE:.0%}"]
        )
        for i, line in enumerate(ph_desc):
            cv2.putText(img, line, (x0+12, y_ph+i*16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (70,70,70), 1)

    def _draw_user_accuracy(self, img, state, x, y, w, h):
        cv2.rectangle(img, (x, y), (x + w, y + h), (18, 18, 18), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (48, 48, 48), 1)
        cv2.putText(img, "active-user accuracy: before vs after fine-tune",
                    (x + 6, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (105,105,105), 1)
        recs = [r for r in state.user_acc_history
                if r.get("user_id") == state.active_user_id
                and r.get("post_acc") is not None]
        if not recs:
            cv2.putText(img, state._training_status,
                        (x + 6, y + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (75,75,75), 1)
            return

        recs = recs[-20:]
        plot_x0, plot_y0 = x + 8, y + 22
        plot_w, plot_h = w - 16, h - 30
        cv2.line(img, (plot_x0, plot_y0 + plot_h), (plot_x0 + plot_w, plot_y0 + plot_h),
                 (55,55,55), 1)
        cv2.line(img, (plot_x0, plot_y0), (plot_x0, plot_y0 + plot_h), (55,55,55), 1)

        def pts_for(key):
            pts = []
            denom = max(1, len(recs) - 1)
            for i, rec in enumerate(recs):
                val = rec.get(key)
                if val is None:
                    continue
                px = plot_x0 + int(i / denom * plot_w)
                py = plot_y0 + int((1.0 - max(0.0, min(1.0, val))) * plot_h)
                pts.append([px, py])
            return pts

        pre_pts = pts_for("pre_acc")
        post_pts = pts_for("post_acc")
        if len(pre_pts) >= 2:
            cv2.polylines(img, [np.array(pre_pts, np.int32).reshape(-1,1,2)],
                          False, (80, 140, 255), 1)
        if len(post_pts) >= 2:
            cv2.polylines(img, [np.array(post_pts, np.int32).reshape(-1,1,2)],
                          False, (80, 230, 120), 2)
        for p in pre_pts[-1:]:
            cv2.circle(img, tuple(p), 3, (80, 140, 255), -1)
        for p in post_pts[-1:]:
            cv2.circle(img, tuple(p), 3, (80, 230, 120), -1)

        last = recs[-1]
        pre = "--" if last.get("pre_acc") is None else f"{last['pre_acc']:.0%}"
        post = "--" if last.get("post_acc") is None else f"{last['post_acc']:.0%}"
        cv2.putText(img, f"pre {pre}  post {post}  n={last.get('n_user', 0)}",
                    (x + w - 170, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.34,
                    (95, 170, 115), 1)

    def _draw_strip(self, img, state, last_trigger_t):
        y0 = _STRIP_Y0
        cv2.rectangle(img, (0, y0), (DASH_W, y0+_STRIP_H), (18,18,18), -1)
        now = time.time()
        if state.phase == 2 and now - last_trigger_t < 0.5:
            cv2.circle(img, (28, y0+30), 11, PHASE2_COL, -1)
            cv2.putText(img, "TRIGGER", (44, y0+35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, PHASE2_COL, 1)
        buf_n = len(imu_buf)
        cv2.putText(img, f"imu buf: {buf_n}/{int(SAMPLE_HZ*BUF_S)}",
                    (180, y0+35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70,70,70), 1)
        cv2.putText(img, f"retrains: {len(state.cv_history)}",
                    (380, y0+35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (70,70,70), 1)
        cv2.putText(img, f"train: {state._training_status}",
                    (540, y0+35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90,90,90), 1)

    def _draw_flash(self, img):
        age = time.time() - self._flash_t
        if age > 2.0 or self._flash_t == 0:
            return
        alpha = max(0.0, 1.0 - age / 2.0)
        ov = img.copy()
        cv2.rectangle(ov, (0, _FLASH_Y0), (DASH_W, DASH_H), self._flash_col, -1)
        cv2.addWeighted(ov, alpha * 0.2, img, 1 - alpha * 0.2, 0, img)
        col = tuple(int(c * max(0.4, alpha)) for c in self._flash_col)
        (tw, _), _ = cv2.getTextSize(self._flash_lbl, cv2.FONT_HERSHEY_DUPLEX, 2.0, 3)
        cx = (DASH_W - tw) // 2
        cy = _FLASH_Y0 + _FLASH_H // 2 + 18
        cv2.putText(img, self._flash_lbl, (cx, cy),
                    cv2.FONT_HERSHEY_DUPLEX, 2.0, col, 3)
        cv2.putText(img, f"{self._flash_conf:.0%}", (cx + tw + 16, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    tuple(int(c * 0.65 * alpha) for c in self._flash_col), 2)

    def _draw_phase_banner(self, img):
        age = time.time() - self._banner_t
        if age > 3.5 or self._banner_t == 0:
            return
        alpha = max(0.0, 1.0 - age / 1.8)
        col   = PHASE2_COL if self._banner_new == 2 else PHASE1_COL
        ov = img.copy()
        cv2.rectangle(ov, (0, 0), (DASH_W, DASH_H), col, -1)
        cv2.addWeighted(ov, alpha * 0.25, img, 1 - alpha * 0.25, 0, img)
        txt = ("HAND LOST - IMU ONLY MODE"
               if self._banner_new == 2 else
               "HAND VISIBLE - VISION TEACHER")
        sub = ("Using latest available classifier"
               if self._banner_new == 2 else
               "Collecting vision-labeled IMU windows")
        (tw, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)
        cv2.putText(img, txt, ((DASH_W-tw)//2, DASH_H//2-10),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0,
                    tuple(int(c * min(1, alpha*2)) for c in col), 2)
        (sw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(img, sub, ((DASH_W-sw)//2, DASH_H//2+22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    tuple(int(c * min(1, alpha*2) * 0.65) for c in col), 1)


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN ──────────────────────────────────────────════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--transport", default=TRANSPORT, choices=["udp", "serial"])
    a = p.parse_args()

    _ensure_mp_model()
    detector = _build_landmarker()

    scaler, clf, le, meta, sel_idx = _load_foundation()
    state = BootstrapState(scaler, clf, le, meta, sel_idx)
    print(f"[init] Phase {state.phase}  classes={list(LABELS.values())}")

    if a.transport == "udp":
        threading.Thread(target=_imu_udp_thread, daemon=True).start()
    else:
        threading.Thread(target=_imu_serial_thread, daemon=True).start()

    threading.Thread(target=_cam_udp_thread, daemon=True).start()
    threading.Thread(target=_external_label_thread, args=(state,), daemon=True).start()

    fsm              = GestureFSM()
    phase2_taps      = DoubleTapTracker(DOUBLE_TAP_WINDOW_S)
    last_cam_frame   = None
    last_cam_ts_us   = 0
    last_hand_seen_t = time.time()

    last_trigger_t = 0.0
    last_imu_ts    = 0
    trigger_active = False
    baseline_buf   = collections.deque(maxlen=30)

    dash = Dashboard()

    print("[main] Running.  Press Q in dashboard window to quit.")
    print("[main] REST YOUR HAND flat on the desk and hold still for ~1 s before gesturing.\n")

    mp_frame_ts = 0

    while True:
        now = time.time()

        # ── Drain camera queue ────────────────────────────────────────────────
        new_frame = None
        while cam_queue:
            new_frame, last_cam_ts_us = cam_queue.popleft()

        if new_frame is not None:
            display_frame = new_frame.copy()

            mp_frame_ts += int(1000 / 15)
            rgb    = cv2.cvtColor(new_frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect_for_video(mp_img, mp_frame_ts)

            if result.hand_landmarks:
                if state.phase != 1:
                    print("[phase] Hand landmarks visible — Phase 1 vision teacher")
                state.phase = 1
                state.drift_buf.clear()
                phase2_taps.reset()
                last_hand_seen_t = now

                lm = result.hand_landmarks[0]
                _draw_landmarks(display_frame, lm)

                label_id = fsm.update(lm, now)
                if label_id is not None:
                    label_str = LABELS.get(label_id, "unknown")
                    ts_us     = (last_cam_ts_us if last_cam_ts_us
                                 else int(now * 1e6) - _ntp_offset_us)
                    dash.gesture_flash(label_str.upper(), 1.0, label_id)
                    print(f"[vision] {label_str.upper()}")
                    win = _imu_window(ts_us)
                    if win and len(win) >= 5:
                        feat = extract_features(win)
                        state.add_sample(feat, label_str, "mediapipe")

                for i, line in enumerate(fsm.debug_strings()):
                    cv2.putText(display_frame, line,
                                (6, display_frame.shape[0] - 8 - (2 - i) * 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160, 160, 160), 1)

            last_cam_frame = display_frame

        hand_missing_s = now - last_hand_seen_t
        if hand_missing_s >= HAND_MISSING_TIMEOUT_S:
            if state.has_classifier():
                if state.phase != 2:
                    print("[phase] Hand absent — Phase 2 IMU-only")
                state.phase = 2
            else:
                state.phase = 1

        # ── Phase-2 IMU trigger ───────────────────────────────────────────────
        if state.phase == 2:
            state.check_drift()
            with imu_lock:
                recent = list(imu_buf)[-30:] if len(imu_buf) >= 30 else []

            if len(recent) >= 10:
                for s in recent:
                    baseline_buf.append(float(np.linalg.norm(s[1:4])))
                baseline = float(np.median(list(baseline_buf)))
                peak     = max(float(np.linalg.norm(s[1:4])) for s in recent[-5:])
                excess   = peak - baseline
                last_ts  = recent[-1][0]
                dt_ms    = (last_ts - last_imu_ts) / 1000 if last_imu_ts else 999

                if excess <= IMU_EXCESS_MS2 * 0.55:
                    trigger_active = False

                if (excess > IMU_EXCESS_MS2
                        and not trigger_active
                        and dt_ms > IMU_COOLDOWN_MS):
                    trigger_active = True
                    last_imu_ts    = last_ts
                    last_trigger_t = now
                    win = _imu_window(last_ts)
                    if win and len(win) >= 5:
                        feat  = extract_features(win)
                        pred, conf = state.predict(feat)
                        if pred and pred != "UNKNOWN" and conf >= CONFIDENCE_GATE:
                            display_label, lid = phase2_taps.resolve(pred, now)
                            state._last_pred = display_label
                            dash.gesture_flash(display_label, conf, lid)
                            print(f"[infer] {display_label}  model={pred}  conf={conf:.2f}")

        # ── Dashboard render ──────────────────────────────────────────────────
        with imu_lock:
            imu_recent = list(imu_buf)[-400:]
        dash.update(state, imu_recent, last_trigger_t, last_cam_frame)

        key = cv2.waitKey(15) & 0xFF
        if key in (ord("1"), ord("2"), ord("3")):
            state.set_active_user(int(chr(key)))
        if key == ord("s"):
            state.export_results()
        if key == ord("q"):
            break

    state.export_results()
    stop_ev.set()
    cv2.destroyAllWindows()
    detector.close()
    print("[main] Stopped.")


if __name__ == "__main__":
    main()
