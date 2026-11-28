"""
Video Reconstruction - build a model of THIS object from THIS video.

Instead of returning a canned template per object category, this module
measures the uploaded footage and returns a per-video description:

* the object's own silhouette (multi-frame scan, refined polygon)
* the part that actually moves, split into *stationary structure* and the
  moving part (for a rotor: separate blades around the hub, not the whole disc)
* the rotation centre (refined by fitting the measured spin)
* the sweep radius, motion type (rotation / translation / static)
* real proportions (aspect preserved, un-calibrated scale) and thickness
* dominant colours sampled from the frames, separately per part

Only OpenCV + NumPy are used, so it works with no API key.
"""

import math
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

MAX_WIDTH = 480          # analysis resolution (px) - keeps GrabCut fast
MAX_DIM_METERS = 0.32    # un-calibrated scale: longest object axis in metres
MIN_OBJECT_FRACTION = 0.01
STABLE_THRESHOLD = 12    # grey-level change under which a pixel counts as static


# --------------------------------------------------------------------------- #
# Frame loading & camera-shake compensation
# --------------------------------------------------------------------------- #

def _read_frames(frame_paths: List[str]) -> List[np.ndarray]:
    frames = []
    for path in frame_paths:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if w > MAX_WIDTH:
            img = cv2.resize(img, (MAX_WIDTH, max(1, int(round(h * MAX_WIDTH / w)))),
                             interpolation=cv2.INTER_AREA)
        frames.append(img)
    return frames


def _stabilise(frames: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Compensate handheld camera shake by registering every frame onto the middle
    frame (ECC, Euclidean motion). Without this, background movement dominates
    the difference images and a static column can look like it is moving.
    """
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    if len(frames) < 3:
        return frames, gray

    ref_idx = len(frames) // 2
    ref = gray[ref_idx]
    h, w = ref.shape[:2]
    aligned = list(frames)
    for i, g in enumerate(gray):
        if i == ref_idx:
            continue
        matrix = _estimate_shake(ref, g)
        if matrix is None:
            continue
        # Ignore absurd registrations (bogus matches, or a lock onto the rotor)
        if float(np.hypot(matrix[0, 2], matrix[1, 2])) > 0.25 * max(h, w):
            continue
        angle = abs(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])))
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if angle > 8.0 or not (0.92 <= scale <= 1.08):
            continue
        frame = cv2.warpAffine(frames[i], cv2.invertAffineTransform(matrix), (w, h),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        aligned[i] = frame
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in aligned]
    return aligned, gray


def _estimate_shake(ref: np.ndarray, moving: np.ndarray) -> Optional[np.ndarray]:
    """
    Return the 2x3 affine that maps `moving` back onto `ref` (camera shake only).

    OpenCV 4 wants a 3x3 warp matrix for ECC and OpenCV 5 wants 2x3, so both are
    attempted and the first that converges is used.
    """
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    for shape in ((3, 3), (2, 3)):
        warp = np.eye(shape[0], shape[1], dtype=np.float32)
        try:
            cv2.findTransformECC(ref, moving, warp, cv2.MOTION_EUCLIDEAN,
                                 criteria, None, 5)
        except cv2.error:
            continue
        matrix = np.asarray(warp, dtype=np.float32)[:2]
        if not np.isfinite(matrix).all():
            continue
        return matrix
    return None


# --------------------------------------------------------------------------- #
# Object segmentation
# --------------------------------------------------------------------------- #

def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return np.where(labels == idx, 255, 0).astype(np.uint8)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _fallback_mask(frame: np.ndarray) -> np.ndarray:
    """Otsu-based object guess for when GrabCut finds nothing useful."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best, best_score = None, -1.0
    for candidate in (th, cv2.bitwise_not(th)):
        candidate = _largest_component(
            cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
        )
        area = cv2.countNonZero(candidate)
        frac = area / float(h * w)
        if frac < 0.01 or frac > 0.85:
            continue
        moments = cv2.moments(candidate)
        if moments["m00"] <= 0:
            continue
        cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        off_centre = np.hypot((cx - w / 2) / w, (cy - h / 2) / h)
        score = frac * (1.0 - off_centre)
        if score > best_score:
            best, best_score = candidate, score
    if best is None:
        best = np.zeros((h, w), np.uint8)
        best[int(h * 0.15):int(h * 0.85), int(w * 0.15):int(w * 0.85)] = 255
    return best


def _clean(mask: np.ndarray) -> np.ndarray:
    # Keep the closing small: a big kernel rounds thin parts (blades) into lobes
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    return _fill_holes(_largest_component(mask))


def _object_mask(frame: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Segment the object in a single frame with GrabCut, with safe fallbacks."""
    h, w = frame.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.05), int(h * 0.05), max(4, int(w * 0.90)), max(4, int(h * 0.90)))
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(frame, mask, rect, bgd, fgd, max(1, int(iterations)), cv2.GC_INIT_WITH_RECT)
        m = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        m = _clean(m)
        if cv2.countNonZero(m) < MIN_OBJECT_FRACTION * h * w:
            m = _fallback_mask(frame)
        return m
    except Exception:
        return _fallback_mask(frame)


def _refine_mask(frame: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """
    Sharpen a coarse mask with a masked GrabCut pass: certain foreground inside
    the eroded prior, probable foreground under the prior, background outside.
    """
    h, w = prior.shape[:2]
    size = max(3, int(0.03 * max(h, w)) | 1)
    kernel = np.ones((size, size), np.uint8)
    inner = cv2.erode(prior, kernel, iterations=1)
    outer = cv2.dilate(prior, kernel, iterations=2)
    if cv2.countNonZero(inner) < 0.004 * h * w:
        inner = cv2.erode(prior, np.ones((3, 3), np.uint8), iterations=1)

    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[outer > 0] = cv2.GC_PR_BGD
    gc[prior > 0] = cv2.GC_PR_FGD
    gc[inner > 0] = cv2.GC_FGD
    # The frame border is background - nothing interesting touches the edge.
    edge = max(1, int(0.015 * max(h, w)))
    gc[:edge, :] = cv2.GC_BGD
    gc[-edge:, :] = cv2.GC_BGD
    gc[:, :edge] = cv2.GC_BGD
    gc[:, -edge:] = cv2.GC_BGD

    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(frame, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return prior
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    if cv2.countNonZero(out) == 0:
        return prior
    out = _clean(out)
    frac = cv2.countNonZero(out) / float(h * w)
    if frac < MIN_OBJECT_FRACTION or frac > 0.9:
        return prior
    return out


def _background_distance_mask(frame: np.ndarray) -> np.ndarray:
    """
    Foreground = pixels whose colour is far from the frame border (wall/table).
    Works well on the plain backgrounds an object is usually filmed against.
    """
    h, w = frame.shape[:2]
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.float32)
    edge = max(3, int(0.02 * max(h, w)))
    band = np.concatenate([
        lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3),
        lab[:, :edge].reshape(-1, 3), lab[:, -edge:].reshape(-1, 3),
    ])
    med = np.median(band, axis=0)
    band_dist = np.linalg.norm(band - med, axis=1)
    base = float(np.median(band_dist))
    spread = float(np.median(np.abs(band_dist - base))) + 1.0
    threshold = base + 3.0 * spread + 10.0
    dist = np.linalg.norm(lab - med, axis=2)
    fg = np.where(dist > threshold, 255, 0).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _clean(fg)


def _candidate_score(mask: np.ndarray, seed: np.ndarray, shape) -> float:
    """How plausible is `mask` as *the* object: contains the motion, compact, inset."""
    h, w = shape
    area = cv2.countNonZero(mask)
    if area == 0:
        return -1e9
    frac = area / float(h * w)
    if frac < 0.01 or frac > 0.85:
        return -1e9
    x, y, bw, bh = cv2.boundingRect(mask)
    compact = area / float(max(1, bw * bh))
    seed_px = int(cv2.countNonZero(seed))
    if seed_px:
        contain = cv2.countNonZero(cv2.bitwise_and(seed, mask)) / float(seed_px)
    else:
        contain = 0.6
    edges = int(x <= 2) + int(y <= 2) + int(x + bw >= w - 2) + int(y + bh >= h - 2)

    # The object is the *tightest* region around the motion, not the biggest:
    # a mask several times larger than the moving part is mostly background.
    # (Blades the segmenter drops are added back from the motion seed later.)
    ratio = area / float(max(1, seed_px)) if seed_px else 2.0
    size_term = -1.2 * min(2.0, abs(math.log(max(ratio, 0.05) / 1.5)))
    return 1.5 * contain + 0.8 * compact + size_term - 0.8 * edges


def _guarded_refine(frame: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """Sharpen with GrabCut, but keep the prior when GrabCut runs away."""
    before = cv2.countNonZero(prior)
    if before == 0:
        return prior
    out = _refine_mask(frame, prior)
    after = cv2.countNonZero(out)
    if after < 0.6 * before or after > 1.35 * before:
        return prior
    overlap = cv2.countNonZero(cv2.bitwise_and(out, prior))
    if overlap < 0.85 * min(before, after):
        return prior
    return out


def _best_candidate(frame: np.ndarray, seed: np.ndarray, iterations: int = 3) -> np.ndarray:
    """Try several segmentations of one frame and keep the most object-like one."""
    h, w = frame.shape[:2]
    candidates = [
        _object_mask(frame, iterations),
        _background_distance_mask(frame),
        _fallback_mask(frame),
    ]
    best, best_score = None, -1e9
    for cand in candidates:
        score = _candidate_score(cand, seed, (h, w))
        if score > best_score:
            best, best_score = cand, score
    if best is None:
        best = _fallback_mask(frame)
    best = _guarded_refine(frame, best)

    # Whatever changes in the clip *is* part of the object, so the silhouette
    # must contain the motion. This keeps thin blades that a segmenter drops.
    # No hole filling here: the moving pixels are speckled, and filling them
    # would turn the whole swept area into one solid block of "object".
    if cv2.countNonZero(seed):
        grown = cv2.dilate(seed, np.ones((5, 5), np.uint8), iterations=1)
        merged = cv2.bitwise_or(best, grown)
        if cv2.countNonZero(merged) < 0.92 * h * w:
            best = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return best


def _scan_object(frames: List[np.ndarray], ref_idx: int, seed: np.ndarray,
                 iterations: int = 3) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray]]:
    """
    Scan the whole clip instead of a single frame: segment several frames spread
    over the motion and merge them into one swept silhouette, while keeping the
    reference frame's own silhouette (that is where the blades' real shape comes
    from).

    Returns (swept_silhouette, reference_silhouette, per_frame_masks).
    """
    n = len(frames)
    picks = sorted({0, n // 3, (2 * n) // 3, n - 1, int(ref_idx)})
    masks = {i: _best_candidate(frames[i], seed, iterations) for i in picks}
    ref_mask = masks[int(ref_idx)]

    # Merge the other frames, but only near the reference silhouette, so a bad
    # segmentation elsewhere cannot drag background into the object.
    h, w = ref_mask.shape[:2]
    x, y, bw, bh = cv2.boundingRect(ref_mask)
    pad_x, pad_y = int(0.25 * bw), int(0.25 * bh)
    window = np.zeros_like(ref_mask)
    window[max(0, y - pad_y):y + bh + pad_y, max(0, x - pad_x):x + bw + pad_x] = 255

    swept = ref_mask.copy()
    for i, mask in masks.items():
        if i == int(ref_idx):
            continue
        swept = cv2.bitwise_or(swept, cv2.bitwise_and(mask, window))
    swept = _guarded_refine(frames[int(ref_idx)], _clean(swept))
    return swept, ref_mask, masks


# --------------------------------------------------------------------------- #
# Motion measurement
# --------------------------------------------------------------------------- #

def _motion_field(gray_frames: List[np.ndarray], ref_idx: Optional[int] = None):
    """
    Per-pixel motion strength across the whole clip, plus an optical-flow field
    measured between *adjacent* frames (large motions stay trackable that way).
    """
    first = gray_frames[0]
    diffs = [
        cv2.GaussianBlur(cv2.absdiff(a, b), (5, 5), 0)
        for a, b in zip(gray_frames, gray_frames[1:])
    ]
    strength = np.max(diffs, axis=0) if diffs else np.zeros_like(first)
    # “steady” = the typical change: tolerates a bit of sensor noise / flicker
    steady = np.median(diffs, axis=0) if diffs else np.zeros_like(first)
    middle = len(gray_frames) // 2 if ref_idx is None else int(ref_idx)
    a = gray_frames[max(0, middle - 1)]
    b = gray_frames[min(len(gray_frames) - 1, middle + 1)]
    flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 21, 4, 5, 1.2, 0)
    return strength, steady, flow


def _polygon(mask: np.ndarray, x0: float, y0: float, bw: float, bh: float,
             min_area_frac: float = 0.004, max_points: int = 64) -> List[List[float]]:
    """Largest contour of `mask` as a simplified polygon in uniform (y-up) units."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < min_area_frac * mask.shape[0] * mask.shape[1]:
        return []
    eps = 0.004 * cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, eps, True).reshape(-1, 2).astype(float)
    if len(approx) > max_points:
        step = int(np.ceil(len(approx) / max_points))
        approx = approx[::step]
    if len(approx) < 3:
        return []
    # Normalise by the object's WIDTH so x and y share one scale (circles stay round)
    points = [((x - x0) / bw, (bh - (y - y0)) / bw) for x, y in approx]
    return [[round(float(u), 4), round(float(v), 4)] for u, v in points]


def _dominant_colours(frame: np.ndarray, mask: np.ndarray, k: int = 3) -> List[str]:
    pixels = frame[mask > 0].reshape(-1, 3)
    if len(pixels) == 0:
        return ["#94a3b8"]
    if len(pixels) > 6000:
        rng = np.random.RandomState(0)
        pixels = pixels[rng.choice(len(pixels), 6000, replace=False)]
    pixels = pixels.astype(np.float32)
    try:
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        k = int(max(1, min(k, len(pixels))))
        _, labels, centres = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
        counts = np.bincount(labels.ravel(), minlength=k)
        order = np.argsort(-counts)
        out = []
        for i in order:
            b, g, r = [int(max(0, min(255, round(v)))) for v in centres[i]]
            out.append("#%02x%02x%02x" % (r, g, b))
        return out
    except Exception:
        b, g, r = [int(max(0, min(255, round(v)))) for v in np.median(pixels, axis=0)]
        return ["#%02x%02x%02x" % (r, g, b)]


def _tracked_points(gray_frames: List[np.ndarray],
                    mask: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Track good features inside `mask` between the two frames around the middle."""
    if len(gray_frames) < 2 or mask is None or cv2.countNonZero(mask) == 0:
        return None
    middle = len(gray_frames) // 2
    a = gray_frames[max(0, middle - 1)]
    b = gray_frames[min(len(gray_frames) - 1, middle + 1)]
    points = cv2.goodFeaturesToTrack(a, maxCorners=300, qualityLevel=0.008,
                                     minDistance=6, mask=mask)
    if points is None or len(points) < 6:
        return None
    tracked, status, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if tracked is None or status is None:
        return None
    ok = status.ravel() == 1
    if int(np.count_nonzero(ok)) < 6:
        return None
    p1 = points[ok].reshape(-1, 2).astype(np.float64)
    p2 = tracked[ok].reshape(-1, 2).astype(np.float64)
    moved = np.linalg.norm(p2 - p1, axis=1)
    # Drop wild tracks (occlusions, motion blur) - keep the coherent majority
    if len(moved) > 10:
        keep = moved <= np.percentile(moved, 92) + 1.0
        if int(np.count_nonzero(keep)) >= 6:
            p1, p2 = p1[keep], p2[keep]
    return p1, p2


def _rotation_fit(p1: np.ndarray, p2: np.ndarray, centre: np.ndarray) -> Optional[Dict[str, float]]:
    """Fit p2 = centre + R(theta)(p1 - centre); return theta and median residual."""
    v1, v2 = p1 - centre, p2 - centre
    r1 = np.linalg.norm(v1, axis=1)
    keep = r1 > 4.0
    if int(np.count_nonzero(keep)) < 6:
        return None
    delta = np.arctan2(v2[keep, 1], v2[keep, 0]) - np.arctan2(v1[keep, 1], v1[keep, 0])
    delta = np.arctan2(np.sin(delta), np.cos(delta))          # wrap to (-pi, pi]
    theta = float(np.median(delta))
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    rotation = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
    predicted = centre + v1 @ rotation.T
    residual = float(np.median(np.linalg.norm(p2 - predicted, axis=1)))
    return {"theta": theta, "residual": residual}


def _rigid_motion(gray_frames: List[np.ndarray], moving_px: np.ndarray,
                  pivot: Optional[Dict[str, float]]) -> Optional[Dict[str, float]]:
    """
    Decide between the two candidate motions by fitting both to tracked feature
    points and comparing residuals:

    * rotation about the pivot: p2 = P + R(theta) (p1 - P)
    * translation:             p2 = p1 + t

    Returns the median residual of each model plus the recovered angle/shift.
    """
    if pivot is None:
        return None
    pairs = _tracked_points(gray_frames, moving_px)
    if pairs is None:
        return None
    p1, p2 = pairs

    shift_vec = np.median(p2 - p1, axis=0)
    residual_translation = float(np.median(np.linalg.norm(p2 - (p1 + shift_vec), axis=1)))

    centre = np.array([float(pivot["x"]), float(pivot["y"])], dtype=np.float64)
    fit = _rotation_fit(p1, p2, centre)
    if fit is None:
        return None
    # A model that explains the motion is not necessarily centred on the hub;
    # refit the centre once so the comparison is fair.
    return {
        "residual_rotation": fit["residual"],
        "residual_translation": residual_translation,
        "angle_deg": abs(math.degrees(fit["theta"])),
        "shift": float(np.linalg.norm(shift_vec)),
    }


def _refine_pivot(gray_frames: List[np.ndarray], moving_px: np.ndarray,
                  pivot: Dict[str, float]) -> Dict[str, float]:
    """
    Move the pivot to the point that the tracked motion actually spins about
    (the hub), searched on a small grid around the moving centroid.
    """
    pairs = _tracked_points(gray_frames, moving_px)
    if pairs is None:
        return pivot
    p1, p2 = pairs
    h, w = moving_px.shape[:2]
    step = max(2.0, 0.04 * max(h, w))
    best = pivot
    best_res = float("inf")
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            centre = np.array([pivot["x"] + dx * step, pivot["y"] + dy * step], dtype=np.float64)
            fit = _rotation_fit(p1, p2, centre)
            if fit is None:
                continue
            # Prefer a well-conditioned centre: penalise drifting off the object
            penalty = 0.05 * math.hypot(dx * step, dy * step)
            score = fit["residual"] + penalty
            if score < best_res:
                best_res = score
                best = {"x": float(centre[0]), "y": float(centre[1])}
    return best


def _motion_kind(strength: np.ndarray, flow: np.ndarray, obj: np.ndarray,
                 moving_px: np.ndarray, pivot: Optional[Dict[str, float]] = None,
                 gray_frames: Optional[List[np.ndarray]] = None) -> str:
    """
    Classify the clip as rotation / translation / static.

    Rotation is recognised geometrically: around the pivot a spinning part's
    flow is *tangential* to the radius, while a sliding part moves in one
    direction and its flow is aligned with the radius for many pixels.
    """
    obj_pixels = int(cv2.countNonZero(obj))
    if obj_pixels == 0:
        return "static"
    moving_pixels = int(cv2.countNonZero(moving_px))
    moving_ratio = moving_pixels / float(obj_pixels)

    region = moving_px > 0 if moving_pixels > max(60, 0.01 * obj_pixels) else obj > 0
    if not np.any(region):
        return "static"

    magnitude = np.hypot(flow[..., 0], flow[..., 1])
    mean_mag = float(np.percentile(magnitude[region], 85))
    changed = float(np.percentile(strength[obj > 0], 95))

    if moving_ratio < 0.02 and changed < 25:
        return "static"
    if mean_mag < 0.35 and changed < 30:
        return "static"

    # Primary test: does the moving part fit a spin about its hub or a slide?
    rigid = _rigid_motion(gray_frames or [], moving_px, pivot)
    if rigid is not None:
        rr = rigid["residual_rotation"]
        rt = rigid["residual_translation"]
        if rr <= 0.7 * rt and rigid["angle_deg"] >= 0.5:
            return "rotation"
        if rt <= 0.7 * rr:
            return "translation"
        # Models are comparably good (small motion): fall back to the angle
        return "rotation" if rigid["angle_deg"] >= 3.0 else "translation"

    ys, xs = np.nonzero(region.astype(np.uint8))
    if pivot is None or len(xs) < 20:
        return "translation"

    dx = xs - float(pivot["x"])
    dy = ys - float(pivot["y"])
    radius = np.hypot(dx, dy)
    fx = flow[ys, xs, 0]
    fy = flow[ys, xs, 1]
    mags = np.hypot(fx, fy)
    keep = (radius > 2.0) & (mags > 0.4)
    if int(np.count_nonzero(keep)) < 10:
        return "translation"

    # |cos| between flow and the radial direction: ~0 means a tangential spin
    radial_cos = np.abs(fx[keep] * dx[keep] + fy[keep] * dy[keep])
    radial_cos = radial_cos / np.maximum(mags[keep] * radius[keep], 1e-6)
    tangentiality = float(np.mean(np.clip(radial_cos, 0.0, 1.0)))
    return "rotation" if tangentiality < 0.4 else "translation"


def _rotation_pivot(moving_px: np.ndarray, obj: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Centre of the moving mass - for a rotor this is the hub/axle, which is the
    mechanical centre of rotation (the stand is static and must be ignored).
    """
    for mask in (moving_px, obj):
        moments = cv2.moments(mask)
        if moments["m00"] > 0:
            return {"x": moments["m10"] / moments["m00"],
                    "y": moments["m01"] / moments["m00"]}
    return None


# --------------------------------------------------------------------------- #
# Splitting a rotating object into structure + rotor blades
# --------------------------------------------------------------------------- #

def _connect_to_pivot(mask: np.ndarray, pivot: Dict[str, float], thickness: int = 3) -> np.ndarray:
    """
    Join every blade component to the hub with a thin rib, so the rotor is one
    polygonal part (the viewer extrudes a single outline and spins it).
    """
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    hub = (int(round(pivot["x"])), int(round(pivot["y"])))
    out = mask.copy()
    if n <= 1:
        return out
    # Only real part-sized components get a rib; stray specks stay unconnected
    min_area = max(20, int(0.15 * float(stats[1:, cv2.CC_STAT_AREA].max())))
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        target = (int(round(cents[i][0])), int(round(cents[i][1])))
        cv2.line(out, hub, target, 255, thickness, cv2.LINE_AA)
    return out


def _column_mask(structure: np.ndarray, obj: np.ndarray,
                 pivot: Dict[str, float]) -> np.ndarray:
    """
    Isolate the standing column: the static body that carries the rotor, i.e.
    the mast running from the base up to the hub, plus its foot.

    Returns an empty mask when the object has no such column (ceiling fan, wall
    mount, floating rotor), so nothing gets cut away wrongly.
    """
    empty = np.zeros_like(structure)
    if structure is None or cv2.countNonZero(structure) == 0:
        return empty
    h, w = structure.shape
    ys, xs = np.nonzero(obj)
    if len(ys) == 0:
        return empty
    obj_bottom = float(ys.max())
    obj_h = float(ys.max() - ys.min()) or 1.0

    count, labels, stats, _ = cv2.connectedComponentsWithStats(structure, 8)
    if count <= 1:
        return empty

    # The mast is the static body that reaches down to the object's foot
    mast, mast_area = None, -1
    bottoms = {}
    for i in range(1, count):
        bottom = stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - 1
        bottoms[i] = bottom
        if bottom >= obj_bottom - 0.06 * obj_h and stats[i, cv2.CC_STAT_AREA] > mast_area:
            mast, mast_area = i, int(stats[i, cv2.CC_STAT_AREA])
    if mast is None:
        return empty

    foot = np.zeros((h, w), np.uint8)
    for i, bottom in bottoms.items():
        if bottom >= obj_bottom - 0.06 * obj_h:
            foot[labels == i] = 255

    mx0 = int(stats[mast, cv2.CC_STAT_LEFT])
    mw = int(stats[mast, cv2.CC_STAT_WIDTH])
    pad = max(2, int(0.25 * mw))
    band = np.zeros((h, w), np.uint8)
    band[:, max(0, mx0 - pad):min(w, mx0 + mw + pad)] = 255
    below_hub = np.zeros((h, w), np.uint8)
    below_hub[int(float(pivot["y"]) - 0.08 * obj_h):, :] = 255

    column = cv2.bitwise_and(structure, cv2.bitwise_and(band, below_hub))
    column = cv2.bitwise_or(column, foot)
    column = cv2.dilate(column, np.ones((3, 3), np.uint8))
    if cv2.countNonZero(column) < 0.03 * cv2.countNonZero(obj):
        return empty
    return column


def _disc_foreground(frame: np.ndarray, disc: np.ndarray, hint: np.ndarray) -> np.ndarray:
    """
    Re-segment just the swept disc of one frame, using the local motion as the
    foreground hint. This recovers the blades' real, crisp shape instead of the
    blurred envelope of where they moved during the whole clip.
    """
    h, w = disc.shape
    if frame is None or hint is None or cv2.countNonZero(hint) == 0:
        return np.zeros((h, w), np.uint8)
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    gc[disc > 0] = cv2.GC_PR_BGD
    core = cv2.bitwise_and(cv2.dilate(hint, np.ones((5, 5), np.uint8), iterations=2), disc)
    gc[core > 0] = cv2.GC_PR_FGD
    solid = cv2.bitwise_and(cv2.erode(hint, np.ones((3, 3), np.uint8)), disc)
    if cv2.countNonZero(solid) < 20:
        solid = core
    gc[solid > 0] = cv2.GC_FGD
    try:
        bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(frame, gc, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except Exception:
        return cv2.bitwise_and(hint, disc)
    out = np.where((gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    out = cv2.bitwise_and(out, disc)
    if cv2.countNonZero(out) < 0.002 * disc.size:
        return cv2.bitwise_and(hint, disc)
    return out


def _rotor_parts(frame_masks: Dict[int, np.ndarray], ref_idx: int,
                 obj: np.ndarray, pivot: Dict[str, float], sweep_px: float,
                 stable: np.ndarray, moving_px: np.ndarray,
                 frame: Optional[np.ndarray] = None,
                 gray_frames: Optional[List[np.ndarray]] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split a rotating assembly into (rotor_blades, stationary_structure).

    The model this must produce: **one stationary column, only the blades spin.**

    * `structure` is exactly the part of the object that never changes from the
      first frame to the last: column, foot, frame, housing.
    * `column` is the standing column under the hub; it is cut out of the rotor
      mask, so a column can never be swept into the spinning part.
    * The blades are the object pixels *inside the swept disc* in a single frame
      (real blade shape, not the whole swept disc), minus stationary pixels.
    """
    h, w = obj.shape[:2]
    px, py = float(pivot["x"]), float(pivot["y"])
    radius = max(6, int(round(sweep_px * 1.03)))
    disc = np.zeros((h, w), np.uint8)
    cv2.circle(disc, (int(round(px)), int(round(py))), radius, 255, -1)
    disc_obj = cv2.bitwise_and(disc, obj)
    obj_area = max(1, cv2.countNonZero(obj))
    disc_area = max(1, cv2.countNonZero(disc_obj))

    single = frame_masks.get(ref_idx)
    if single is None or cv2.countNonZero(cv2.bitwise_and(single, disc)) == 0:
        single = obj

    # The blades at this instant: segment the disc of this frame with the local
    # frame-to-frame change as the hint (a thin blade + a few px of trail).
    hint = None
    if gray_frames is not None and len(gray_frames) > 1:
        a = gray_frames[ref_idx]
        b = gray_frames[min(len(gray_frames) - 1, ref_idx + 1)] if ref_idx + 1 < len(gray_frames) \
            else gray_frames[max(0, ref_idx - 1)]
        diff = cv2.GaussianBlur(cv2.absdiff(a, b), (5, 5), 0)
        hint = np.where(diff > 12, 255, 0).astype(np.uint8)
        hint = cv2.morphologyEx(hint, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        hint = cv2.bitwise_and(hint, disc)
    blades_now = _disc_foreground(frame, disc, hint)
    if cv2.countNonZero(blades_now) == 0:
        blades_now = cv2.bitwise_and(single, disc_obj)

    # --- 1. the stationary part: whatever never moves ---------------------
    structure = cv2.bitwise_and(single, stable)
    if cv2.countNonZero(structure) < 0.05 * cv2.countNonZero(stable):
        structure = cv2.bitwise_and(obj, stable)
    structure = cv2.morphologyEx(structure, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(structure, 8)
    if count > 2:
        areas = stats[1:, cv2.CC_STAT_AREA]
        floor = 0.2 * float(areas.max())
        keep = [i + 1 for i, area in enumerate(areas) if area >= floor]
        structure = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
    structure = cv2.morphologyEx(structure, cv2.MORPH_CLOSE,
                                 np.ones((7, 7), np.uint8), iterations=2)
    structure = _fill_holes(structure)
    structure = cv2.bitwise_and(structure, obj)

    # --- 2. the column that must stay still --------------------------------
    column = _column_mask(structure, obj, pivot)

    # --- 3. the blades: moving object pixels inside the sweep --------------
    def blades_from(mask: np.ndarray) -> np.ndarray:
        out = cv2.bitwise_and(mask, disc_obj)
        out[stable > 0] = 0
        if cv2.countNonZero(column):
            out[column > 0] = 0
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Drop speckle *before* solidifying: a few stray pixels closed together
        # with a blade would turn into a blob glued to the rotor.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(out, 8)
        if count > 2:
            areas = stats[1:, cv2.CC_STAT_AREA]
            floor = max(20, 0.18 * float(areas.max()))
            keep = [i + 1 for i, area in enumerate(areas) if area >= floor]
            out = np.where(np.isin(labels, keep), 255, 0).astype(np.uint8)
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
        return _fill_holes(out)

    blades = blades_from(blades_now)
    if cv2.countNonZero(blades) < max(40, 0.0015 * obj_area):
        blades = blades_from(single)
    if cv2.countNonZero(blades) < max(40, 0.0015 * obj_area):
        blades = blades_from(moving_px)          # fall back to the swept pixels
    if cv2.countNonZero(blades) > 0.75 * disc_area:
        # A "rotor" that fills the whole disc would spin the entire swept area;
        # keep only the parts that genuinely change instead.
        blades = blades_from(moving_px)
    if cv2.countNonZero(blades) == 0:
        blades = cv2.bitwise_and(single, disc_obj)

    # --- 4. one polygonal part: thin hub ribs join the blades ---------------
    # No hole filling after this: the ribs + blades can enclose a sector, and
    # filling it would turn the rotor into a solid lobe instead of blades.
    blades = _connect_to_pivot(blades, pivot, thickness=max(2, int(round(radius * 0.05))))

    if cv2.countNonZero(structure) == 0:
        structure = cv2.bitwise_and(obj, cv2.bitwise_not(_largest_component(blades)))
    return blades, structure


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def analyze_frames(frame_paths: List[str], max_dim_meters: float = MAX_DIM_METERS,
                   variant: int = 0) -> Dict[str, Any]:
    """
    Build a per-video geometric description from the extracted frames.

    Args:
        variant: attempt index. Each increment re-measures the clip from a
            different reference frame with slightly different thresholds, so a
            "remake" produces a genuinely different reconstruction.

    Returns a dict with ``ok=False`` (plus a ``reason``) when the footage is
    unusable, so callers can fall back to template geometry.
    """
    frames = _read_frames(frame_paths or [])
    if len(frames) < 2:
        return {"ok": False, "reason": "need at least two frames"}

    h, w = frames[0].shape[:2]
    frames = [f if f.shape[:2] == (h, w) else cv2.resize(f, (w, h)) for f in frames]

    # Remove handheld camera drift so only the object's own motion is measured
    frames, gray = _stabilise(frames)

    variant = max(0, int(variant))
    n = len(frames)
    ref_idx = (n // 2 + variant) % n
    middle = frames[ref_idx]

    strength, steady, flow = _motion_field(gray, ref_idx)

    # Where does anything change at all? A segmentation-independent seed, used
    # both to pick the best object scan and to locate the moving part.
    motion_threshold = 20 + 4 * (variant % 3)
    seed = np.where(strength > motion_threshold, 255, 0).astype(np.uint8)
    seed = cv2.morphologyEx(seed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    swept_mask, ref_mask, frame_masks = _scan_object(
        frames, ref_idx, seed, iterations=3 + (variant % 2)
    )
    if cv2.countNonZero(ref_mask) < MIN_OBJECT_FRACTION * h * w:
        return {"ok": False, "reason": "object not found in the frames"}

    def static_in(mask):
        """Pixels of `mask` that stay put from the first frame to the last."""
        still = np.where((steady < STABLE_THRESHOLD) & (strength < 4 * STABLE_THRESHOLD)
                         & (mask > 0), 255, 0).astype(np.uint8)
        return cv2.morphologyEx(still, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    def moving_in(mask):
        m = cv2.bitwise_and(seed, mask)
        # A pixel that stays put for the whole clip is never part of the moving
        # part: this is what keeps the column out of the rotor and out of the
        # motion fit (otherwise a still pole votes for translation).
        still = static_in(mask)
        if cv2.countNonZero(still):
            m[still > 0] = 0
        m = cv2.dilate(m, np.ones((7, 7), np.uint8), iterations=2)
        return cv2.bitwise_and(m, mask)

    obj = ref_mask
    stable = static_in(obj)
    moving_px = moving_in(obj)
    pivot = _rotation_pivot(moving_px, obj)
    if pivot is not None:
        pivot = _refine_pivot(gray, moving_px, pivot)
    motion_kind = _motion_kind(strength, flow, obj, moving_px, pivot, gray)

    if motion_kind == "rotation" and cv2.countNonZero(swept_mask) > 0:
        # A spinning rotor sweeps: the silhouette legitimately covers the disc
        obj = swept_mask
        stable = static_in(obj)
        moving_px = moving_in(obj)
        if pivot is not None:
            pivot = _refine_pivot(gray, moving_px, pivot)

    x0, y0, bw, bh = cv2.boundingRect(_largest_component(obj))
    if bw <= 2 or bh <= 2:
        return {"ok": False, "reason": "degenerate object region"}

    sweep_px = 0.0
    disc_px = 0.0
    if pivot is not None and cv2.countNonZero(moving_px):
        ys, xs = np.nonzero(moving_px)
        radii = np.hypot(xs + 0.5 - pivot["x"], ys + 0.5 - pivot["y"])
        sweep_px = float(np.percentile(radii, 95))
        # The swept disc must cover every blade position, including tips that
        # only a couple of frames reach, otherwise their leftover shows up as a
        # phantom fin on the stationary part.
        disc_px = float(np.percentile(radii, 99))

    if motion_kind == "rotation" and pivot is not None and sweep_px > 4:
        moving_part, static_part = _rotor_parts(
            frame_masks, ref_idx, obj, pivot, max(disc_px, sweep_px),
            stable, moving_px, frame=middle, gray_frames=gray,
        )
    else:
        # Linear / unresolved: the moving pixels themselves travel together
        moving_part = np.zeros((h, w), np.uint8)
        if cv2.countNonZero(moving_px) >= 0.001 * h * w:
            hull_pts = []
            contours, _ = cv2.findContours(moving_px, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                if cv2.contourArea(c) > 0.0008 * h * w:
                    hull_pts.extend(c.reshape(-1, 2).tolist())
            if len(hull_pts) >= 3:
                hull = cv2.convexHull(np.array(hull_pts, np.int32))
                cv2.drawContours(moving_part, [hull], -1, 255, thickness=cv2.FILLED)
                moving_part = cv2.bitwise_and(moving_part, obj)
            else:
                moving_part = cv2.bitwise_and(moving_px, obj)
        static_part = cv2.bitwise_and(obj, cv2.bitwise_not(moving_part))

    moving_part = _largest_component(moving_part) if cv2.countNonZero(moving_part) else moving_part
    if cv2.countNonZero(static_part) == 0:
        static_part = obj

    mpp = max_dim_meters / float(max(bw, bh))          # metres per pixel
    unit_scale = mpp * bw                             # metres per normalised unit
    object_w = bw * mpp
    object_h = bh * mpp
    thickness = round(min(0.05, max(0.006, 0.15 * min(object_w, object_h))), 4)

    static_poly = _polygon(static_part, x0, y0, float(bw), float(bh))
    moving_poly = _polygon(moving_part, x0, y0, float(bw), float(bh), min_area_frac=0.002)
    if not static_poly and not moving_poly:
        return {"ok": False, "reason": "silhouette extraction failed"}

    static_colours = _dominant_colours(middle, static_part if cv2.countNonZero(static_part)
                                       else obj)
    moving_colours = _dominant_colours(middle, moving_part if cv2.countNonZero(moving_part)
                                       else obj)

    # Pivot + sweep radius in the same normalised units as the polygons
    if pivot:
        pivot_u = (pivot["x"] - x0) / bw
        pivot_v = (bh - (pivot["y"] - y0)) / bw
        ys, xs = np.nonzero(moving_part if cv2.countNonZero(moving_part) else moving_px)
        if len(xs):
            radii = np.hypot((xs + 0.5 - pivot["x"]) / bw, (ys + 0.5 - pivot["y"]) / bw)
            sweep_radius = float(np.percentile(radii, 95))
        else:
            sweep_radius = 0.0
    else:
        pivot_u, pivot_v, sweep_radius = 0.5, 0.5, 0.0

    # Physical extents per part, used by the URDF exporter
    def _part_dims(mask: np.ndarray) -> Dict[str, float]:
        if cv2.countNonZero(mask) == 0:
            return {"x": round(object_w * 0.3, 4), "y": round(object_h * 0.3, 4),
                    "z": thickness, "mass": 0.4}
        _, _, pw, ph = cv2.boundingRect(_largest_component(mask))
        return {
            "x": round(max(0.01, pw * mpp), 4),
            "y": round(max(0.01, ph * mpp), 4),
            "z": thickness,
            "mass": round(max(0.2, 2.0 * (pw * ph) / float(bw * bh)), 2),
        }

    return {
        "ok": True,
        "variant": variant,
        "frame_size": [int(w), int(h)],
        "bbox": [int(x0), int(y0), int(bw), int(bh)],
        "unit_scale": round(unit_scale, 5),
        "thickness": thickness,
        "size": {"x": round(object_w, 4), "y": round(object_h, 4), "z": thickness},
        "static_polygon": static_poly,
        "moving_polygon": moving_poly,
        "static_color": static_colours[0],
        "moving_color": moving_colours[0],
        "colors": static_colours + moving_colours,
        "motion": motion_kind,
        "pivot": [round(float(pivot_u), 4), round(float(pivot_v), 4)],
        "sweep_radius": round(sweep_radius, 4),
        "dimensions": {"base": _part_dims(static_part), "child": _part_dims(moving_part)},
        "source": "video-silhouette",
    }


def geometry_joint_alignment(joints: List[Dict[str, Any]], geometry: Dict[str, Any]):
    """
    Align the first kinematic joint with what the video shows: pivot at the
    measured centre of rotation, continuous spin when the object rotates.
    """
    if not geometry or not geometry.get("ok") or not joints:
        return joints
    joint = joints[0]
    pivot = geometry.get("pivot") or [0.5, 0.5]
    scale = float(geometry.get("unit_scale") or 0.3)
    joint["origin"] = {
        "x": round(pivot[0] * scale, 4),
        "y": round(pivot[1] * scale, 4),
        "z": 0.0,
    }
    if geometry.get("motion") == "rotation":
        joint["type"] = "continuous"
        joint["axis"] = [0.0, 0.0, 1.0]
        limits = dict(joint.get("limits") or {})
        limits.update({"lower": -3.1416, "upper": 3.1416})
        joint["limits"] = limits
    return joints


__all__ = ["analyze_frames", "geometry_joint_alignment"]
