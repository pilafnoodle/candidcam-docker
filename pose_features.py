"""
pose_features.py
─────────────────
Extract geometric features from 33 MediaPipe Pose landmarks for
pose-interestingness classification.

Input  : (33, 3) ndarray  – normalised (x, y, z) per landmark
Output : (36,) ndarray    – engineered feature vector

v2 — redesigned to reduce false positives on "arms visible" poses.
     All distances are normalised by torso length for scale invariance.
     Adds wrist-height, cross-body, hand-above-head, leg-lift, and
     arm-elevation features.
"""

import numpy as np

# ── MediaPipe landmark indices ──────────────────────────────────────────
# https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW,    R_ELBOW    = 13, 14
L_WRIST,    R_WRIST    = 15, 16
L_HIP,      R_HIP      = 23, 24
L_KNEE,     R_KNEE     = 25, 26
L_ANKLE,    R_ANKLE    = 27, 28
NOSE                   = 0


# ── helpers ─────────────────────────────────────────────────────────────
def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex **b** (in degrees) formed by segments a→b→c."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


# ── public API ──────────────────────────────────────────────────────────
def extract_features(landmarks: np.ndarray) -> np.ndarray:
    """
    Parameters
    ----------
    landmarks : (33, 3) ndarray – (x, y, z) for each landmark,
                values in [0, 1] (normalised image coords).

    Returns
    -------
    features : (36,) ndarray of float32
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    assert lm.shape == (33, 3), f"Expected shape (33,3), got {lm.shape}"

    feats = []

    # ── Reference measurements ──────────────────────────────────────────
    mid_hip      = (lm[L_HIP] + lm[R_HIP]) / 2.0
    mid_shoulder = (lm[L_SHOULDER] + lm[R_SHOULDER]) / 2.0
    torso_len    = _dist(mid_shoulder, mid_hip) + 1e-8  # for normalisation

    # ── 1. Joint angles (8) ─────────────────────────────────────────────
    l_elbow_ang  = _angle(lm[L_SHOULDER], lm[L_ELBOW],  lm[L_WRIST])
    r_elbow_ang  = _angle(lm[R_SHOULDER], lm[R_ELBOW],  lm[R_WRIST])
    l_should_ang = _angle(lm[L_HIP],      lm[L_SHOULDER], lm[L_ELBOW])
    r_should_ang = _angle(lm[R_HIP],      lm[R_SHOULDER], lm[R_ELBOW])
    l_hip_ang    = _angle(lm[L_SHOULDER], lm[L_HIP],    lm[L_KNEE])
    r_hip_ang    = _angle(lm[R_SHOULDER], lm[R_HIP],    lm[R_KNEE])
    l_knee_ang   = _angle(lm[L_HIP],      lm[L_KNEE],   lm[L_ANKLE])
    r_knee_ang   = _angle(lm[R_HIP],      lm[R_KNEE],   lm[R_ANKLE])

    feats.extend([
        l_elbow_ang, r_elbow_ang,
        l_should_ang, r_should_ang,
        l_hip_ang, r_hip_ang,
        l_knee_ang, r_knee_ang,
    ])

    # ── 2. Left-Right asymmetry (4) ─────────────────────────────────────
    feats.append(abs(l_elbow_ang  - r_elbow_ang))   # elbow asymmetry
    feats.append(abs(l_should_ang - r_should_ang))   # shoulder asymmetry
    feats.append(abs(l_hip_ang   - r_hip_ang))       # hip asymmetry
    feats.append(abs(l_knee_ang  - r_knee_ang))      # knee asymmetry

    # ── 3. Normalised extension ratios (4) ──────────────────────────────
    # Distances divided by torso length → scale-invariant
    feats.append(_dist(lm[L_WRIST], mid_hip) / torso_len)  # L hand ext
    feats.append(_dist(lm[R_WRIST], mid_hip) / torso_len)  # R hand ext
    feats.append(_dist(lm[L_ANKLE], mid_hip) / torso_len)  # L foot ext
    feats.append(_dist(lm[R_ANKLE], mid_hip) / torso_len)  # R foot ext

    # ── 4. Torso tilt (2) ──────────────────────────────────────────────
    dx = lm[R_SHOULDER][0] - lm[L_SHOULDER][0]
    dy = lm[R_SHOULDER][1] - lm[L_SHOULDER][1]
    feats.append(float(np.degrees(np.arctan2(dy, dx + 1e-8))))  # shoulder tilt

    dx_h = lm[R_HIP][0] - lm[L_HIP][0]
    dy_h = lm[R_HIP][1] - lm[L_HIP][1]
    feats.append(float(np.degrees(np.arctan2(dy_h, dx_h + 1e-8))))  # hip tilt

    # ── 5. Arm-body angle (2) ──────────────────────────────────────────
    feats.append(_angle(mid_hip, lm[L_SHOULDER], lm[L_WRIST]))  # L arm spread
    feats.append(_angle(mid_hip, lm[R_SHOULDER], lm[R_WRIST]))  # R arm spread

    # ── 6. Centre-of-mass offset (2) ───────────────────────────────────
    com = lm[:, :2].mean(axis=0)
    feats.append(float(com[0] - 0.5))  # x offset from image centre
    feats.append(float(com[1] - 0.5))  # y offset from image centre

    # ── 7. Overall spread (1) ──────────────────────────────────────────
    bb_min = lm[:, :2].min(axis=0)
    bb_max = lm[:, :2].max(axis=0)
    bb_area = float(np.prod(bb_max - bb_min))
    feats.append(bb_area)

    # ── 8. Vertical distribution (1) ──────────────────────────────────
    feats.append(float(np.std(lm[:, 1])))  # y-coord std dev

    # ════════════════════════════════════════════════════════════════════
    # NEW FEATURES (v2) — designed to reduce false positives
    # ════════════════════════════════════════════════════════════════════

    # ── 9. Wrist height relative to shoulder (2) ───────────────────────
    #   Positive = wrist above shoulder, negative = below.
    #   Note: y increases downward in image coords.
    l_wrist_above = (lm[L_SHOULDER][1] - lm[L_WRIST][1]) / torso_len
    r_wrist_above = (lm[R_SHOULDER][1] - lm[R_WRIST][1]) / torso_len
    feats.append(l_wrist_above)
    feats.append(r_wrist_above)

    # ── 10. Hand above head (2) ────────────────────────────────────────
    #   How far wrist is above the nose (normalised by torso).
    l_above_head = (lm[NOSE][1] - lm[L_WRIST][1]) / torso_len
    r_above_head = (lm[NOSE][1] - lm[R_WRIST][1]) / torso_len
    feats.append(max(l_above_head, 0.0))  # clamp: only positive = above
    feats.append(max(r_above_head, 0.0))

    # ── 11. Wrist crosses midline (2) ──────────────────────────────────
    #   How far the wrist crosses past the opposite shoulder (x-axis).
    body_midx = mid_shoulder[0]
    l_cross = (body_midx - lm[L_WRIST][0]) / torso_len  # positive if L crosses right
    r_cross = (lm[R_WRIST][0] - body_midx) / torso_len  # positive if R crosses left
    feats.append(max(l_cross, 0.0))   # only count crossing, not same-side
    feats.append(max(r_cross, 0.0))

    # ── 12. Leg lift (2) ───────────────────────────────────────────────
    #   How far knee is raised above hip (positive = lifted).
    l_leg_lift = (lm[L_HIP][1] - lm[L_KNEE][1]) / torso_len
    r_leg_lift = (lm[R_HIP][1] - lm[R_KNEE][1]) / torso_len
    feats.append(max(l_leg_lift, 0.0))
    feats.append(max(r_leg_lift, 0.0))

    # ── 13. Arm elevation from vertical (2) ────────────────────────────
    #   Angle of upper arm relative to straight-down (0°=hanging, 180°=overhead).
    down = np.array([0.0, 1.0, 0.0])  # straight down in image coords
    l_upper = lm[L_ELBOW] - lm[L_SHOULDER]
    r_upper = lm[R_ELBOW] - lm[R_SHOULDER]
    cos_l = np.dot(l_upper, down) / (np.linalg.norm(l_upper) + 1e-8)
    cos_r = np.dot(r_upper, down) / (np.linalg.norm(r_upper) + 1e-8)
    feats.append(float(np.degrees(np.arccos(np.clip(cos_l, -1, 1)))))
    feats.append(float(np.degrees(np.arccos(np.clip(cos_r, -1, 1)))))

    # ── 14. Torso forward lean (1) ─────────────────────────────────────
    #   Angle between shoulder-mid→hip-mid and vertical.
    torso_vec = mid_hip - mid_shoulder
    cos_torso = np.dot(torso_vec[:2], np.array([0.0, 1.0])) / (
        np.linalg.norm(torso_vec[:2]) + 1e-8
    )
    feats.append(float(np.degrees(np.arccos(np.clip(cos_torso, -1, 1)))))

    # ── 15. Overall limb asymmetry (1) ─────────────────────────────────
    #   Combined measure of how asymmetric the full pose is.
    l_arm_vec = lm[L_WRIST] - lm[L_SHOULDER]
    r_arm_vec = lm[R_WRIST] - lm[R_SHOULDER]
    l_leg_vec = lm[L_ANKLE] - lm[L_HIP]
    r_leg_vec = lm[R_ANKLE] - lm[R_HIP]
    # Mirror the right side (negate x) and compare to left
    r_arm_mirrored = r_arm_vec.copy()
    r_arm_mirrored[0] = -r_arm_mirrored[0]
    r_leg_mirrored = r_leg_vec.copy()
    r_leg_mirrored[0] = -r_leg_mirrored[0]
    arm_asym = _dist(l_arm_vec, r_arm_mirrored) / torso_len
    leg_asym = _dist(l_leg_vec, r_leg_mirrored) / torso_len
    feats.append(arm_asym + leg_asym)

    assert len(feats) == 36, f"Expected 36 features, got {len(feats)}"
    return np.array(feats, dtype=np.float32)
