"""
Invisibility Cloak — Real-Time Background Substitution with Hand Gesture Control
==================================================================================

What this program does
-----------------------
1. Opens your webcam.
2. Captures the very first frame as the "empty room" background.
3. Every frame after that, it uses MediaPipe's Selfie Segmentation model to
   figure out which pixels belong to "person" and which belong to "background".
4. Wherever the model says "person", it draws the stored background image
   instead of you -> you appear to vanish (like Harry Potter's cloak).
5. It also runs MediaPipe Hand Landmarker on the same feed. If it sees you
   hold up an open palm, it flips invisibility ON or OFF.
6. The mask is smoothed over time (temporal smoothing) and cleaned up with
   morphology so the edges don't flicker frame-to-frame.
7. FPS is drawn in the corner. Press Q to quit.

Models
------
This script needs two small ".tflite"/".task" model files from Google.
On first run, it downloads them automatically into the "models/" folder.
You do NOT need to find or download them yourself — just run the script
with an internet connection once. After that, it works offline.

Author note: every class/function below has a comment explaining *why*
it exists, not just what it does, since this is meant to be readable by
someone learning computer vision for the first time.
"""

import os
import sys
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ---------------------------------------------------------------------------
# CONFIGURATION — tweak these if you want to experiment
# ---------------------------------------------------------------------------

# Folder where the downloaded AI models live.
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

SEGMENTER_MODEL_PATH = os.path.join(MODEL_DIR, "selfie_segmenter.tflite")
SEGMENTER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter/float16/latest/selfie_segmenter.tflite"
)

HAND_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# How confident the segmenter must be that a pixel is "person" before we
# treat it as part of the body. Range 0.0 - 1.0. Lower = more aggressive
# (catches more of you, but also more false positives on the background).
SEGMENTATION_THRESHOLD = 0.5

# Temporal smoothing factor for the mask, between 0 and 1.
# Higher = smoother / less flicker, but more "ghosting" lag when you move --
# a stale mask position lingers for several frames, visible as a faint
# shadow trailing your actual position. Lower = more responsive, less
# ghosting, but slightly more flicker on a static pose. 0.35 favors
# responsiveness, since lingering ghosting is the more noticeable problem
# in practice, especially at lower FPS where each frame spans more real time.
MASK_SMOOTHING_ALPHA = 0.35

# How many consecutive frames an open-palm gesture must be seen before we
# trust it. This stops a single bad frame from accidentally toggling things.
GESTURE_CONFIRM_FRAMES = 5

# Minimum seconds between two toggles, so one held-up palm doesn't rapidly
# flip invisibility on/off/on/off while you hold your hand up.
TOGGLE_COOLDOWN_SECONDS = 1.5

# Smoothing factor for the LIVE-FOLLOWING two-hand framed rectangle.
# Higher = steadier/less jittery box, but a bit more "lag" as your hands
# move quickly. Lower = snappier tracking, more jitter. This only affects
# how smoothly the box MOVES while visible -- it never delays the box
# disappearing once your hands are gone (see MISSING_HAND_TOLERANCE_FRAMES).
RECT_SMOOTHING_ALPHA = 0.5

# How many consecutive frames the two-hand frame shape is allowed to be
# briefly lost (e.g. one bad detection frame) before we actually clear the
# rectangle. Keep this small -- it exists only to avoid flicker on a single
# missed frame, NOT to make the rectangle linger after you lower your hands.
MISSING_HAND_TOLERANCE_FRAMES = 2

# Webcam device index. 0 is almost always your default/built-in webcam.
# If you have multiple cameras and the wrong one opens, try 1, 2, etc.
CAMERA_INDEX = 0

# Capture resolution. 640x480 is a deliberately modest choice -- it keeps
# both AI models fast enough for smooth real-time FPS on typical laptops,
# without losing meaningful segmentation/hand-tracking accuracy (both
# models internally downscale further than this anyway). If your webcam
# doesn't support this exact size, OpenCV will pick the closest one it can.
CAPTURE_WIDTH = 640
CAPTURE_HEIGHT = 480

WINDOW_NAME = "Invisibility Cloak - Press Q to quit"


# ---------------------------------------------------------------------------
# STEP 0: Make sure the AI model files exist, downloading them if needed.
# ---------------------------------------------------------------------------
def ensure_models_downloaded():
    """
    The segmentation and hand-tracking features are powered by small neural
    network files that MediaPipe needs on disk. They are not part of the
    'pip install mediapipe' package itself, so we fetch them here the first
    time the program runs. Subsequent runs will find them already on disk
    and skip the download.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    downloads = [
        ("Selfie Segmentation model", SEGMENTER_MODEL_PATH, SEGMENTER_MODEL_URL),
        ("Hand Landmarker model", HAND_MODEL_PATH, HAND_MODEL_URL),
    ]

    for friendly_name, path, url in downloads:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            continue
        print(f"[setup] Downloading {friendly_name} (one-time, ~5-10 MB)...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"[setup] Saved to {path}")
        except Exception as exc:
            print(f"[ERROR] Could not download {friendly_name}.")
            print(f"        URL tried: {url}")
            print(f"        Reason: {exc}")
            print("        Check your internet connection and try again.")
            sys.exit(1)


# ---------------------------------------------------------------------------
# STEP 1: A small helper class that smooths a flickery mask over time.
# ---------------------------------------------------------------------------
class MaskSmoother:
    """
    Raw per-frame segmentation masks are noisy: a pixel near your silhouette's
    edge might flip between "person" and "background" from one frame to the
    next, causing a visible flicker. This class fixes that by blending the
    new mask with a running memory of recent masks (an exponential moving
    average), so changes happen gradually instead of instantly.
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        self._smoothed = None  # will hold a float32 mask, values 0..1

    def update(self, new_mask: np.ndarray) -> np.ndarray:
        new_mask = new_mask.astype(np.float32)
        if self._smoothed is None or self._smoothed.shape != new_mask.shape:
            # First frame ever, or resolution changed: just start fresh.
            self._smoothed = new_mask
        else:
            # Blend: mostly keep the old smoothed value, nudge it toward the
            # new reading. This is the classic "low-pass filter" trick.
            self._smoothed = (
                self.alpha * self._smoothed + (1.0 - self.alpha) * new_mask
            )
        return self._smoothed


class RectSmoother:
    """
    Smooths the live-following framed rectangle's position so it doesn't
    jitter pixel-to-pixel as your hands naturally shake slightly, while
    still disappearing INSTANTLY the moment hands are no longer detected
    (no smoothing delay on disappearance — that's what makes "remove your
    hands -> rectangle is gone" feel immediate and responsive).
    """

    def __init__(self, alpha: float):
        self.alpha = alpha
        self.current = None  # (x1, y1, x2, y2) or None

    def update(self, new_rect):
        if new_rect is None:
            # Hands gone (or shape no longer held) -> clear immediately,
            # no fade-out, no lingering rectangle.
            self.current = None
            return None

        if self.current is None:
            # First frame the rectangle appears -- snap to it directly so
            # there's no "growing in from nothing" lag on appearance.
            self.current = new_rect
        else:
            self.current = tuple(
                int(self.alpha * old + (1.0 - self.alpha) * new)
                for old, new in zip(self.current, new_rect)
            )
        return self.current


# ---------------------------------------------------------------------------
# STEP 2: A helper that decides "is this hand an open palm?" from landmarks.
# ---------------------------------------------------------------------------
def is_open_palm(hand_landmarks) -> bool:
    """
    MediaPipe's Hand Landmarker gives us 21 (x, y, z) points per hand,
    each one a known joint (fingertip, knuckle, wrist, etc.).

    A simple, reliable way to detect an "open palm" gesture without any
    extra machine learning is to check whether each fingertip is farther
    from the wrist than the corresponding lower knuckle is. If all four
    fingers (index, middle, ring, pinky) are extended outward, we call
    it an open palm.

    We deliberately ignore the thumb, since thumb extension is measured
    differently (it moves sideways, not up) and including it correctly
    needs extra geometry that isn't worth the complexity for this project.
    """
    landmarks = hand_landmarks  # list of 21 landmark objects with .x, .y

    # Landmark indices, per MediaPipe's hand model:
    # 0 = wrist
    # 5,6,7,8   = index finger (knuckle -> tip)
    # 9,10,11,12 = middle finger
    # 13,14,15,16 = ring finger
    # 17,18,19,20 = pinky finger
    wrist = landmarks[0]

    finger_tip_and_knuckle_pairs = [
        (8, 5),    # index tip, index base knuckle
        (12, 9),   # middle tip, middle base knuckle
        (16, 13),  # ring tip, ring base knuckle
        (20, 17),  # pinky tip, pinky base knuckle
    ]

    def distance(a, b):
        return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5

    extended_fingers = 0
    for tip_idx, knuckle_idx in finger_tip_and_knuckle_pairs:
        tip = landmarks[tip_idx]
        knuckle = landmarks[knuckle_idx]
        if distance(tip, wrist) > distance(knuckle, wrist):
            extended_fingers += 1

    # Require all 4 tracked fingers extended to call it an open palm.
    return extended_fingers == 4


def _landmark_distance(a, b) -> float:
    """Plain 2D Euclidean distance between two MediaPipe landmark points."""
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def is_l_shape_hand(hand_landmarks) -> bool:
    """
    Detects a hand held like an 'L' / camera-framing corner: thumb and index
    finger spread apart from each other, with the index finger extended.
    This is the gesture people naturally make when "framing" something with
    their hands — exactly the shape used by our two-hand rectangle feature.

    We measure the spread between thumb tip (landmark 4) and index tip
    (landmark 8) relative to the hand's own size (wrist-to-middle-knuckle
    distance), so this works regardless of how close or far the hand is
    from the camera.
    """
    wrist = hand_landmarks[0]
    middle_knuckle = hand_landmarks[9]
    hand_size = _landmark_distance(wrist, middle_knuckle)
    if hand_size < 1e-6:
        return False  # degenerate/invalid landmarks, can't measure

    thumb_tip = hand_landmarks[4]
    index_tip = hand_landmarks[8]
    index_base = hand_landmarks[5]

    spread = _landmark_distance(thumb_tip, index_tip)
    index_extended = _landmark_distance(index_tip, wrist) > _landmark_distance(
        index_base, wrist
    )

    # The spread threshold (0.6x hand size) was tuned so a relaxed/curled
    # hand doesn't trigger it, but a deliberate "L" shape reliably does.
    return index_extended and (spread > 0.6 * hand_size)


def get_two_hand_frame_rect(hand_a, hand_b, frame_width: int, frame_height: int):
    """
    Given two hands (each a list of 21 landmarks), returns a pixel-space
    bounding rectangle (x1, y1, x2, y2) spanning both hands' thumb and
    index fingertips. This is what turns "two hands held apart in an L
    shape" into an actual rectangular region on screen.

    We use the bounding box of all 4 fingertips (thumb+index from each
    hand) rather than requiring a precise corner-to-corner match, since
    exact hand orientation varies a lot from person to person — this way
    it works as long as the two hands are roughly spread to opposite
    corners of the area you want to frame.
    """
    points = []
    for hand in (hand_a, hand_b):
        for landmark_idx in (4, 8):  # thumb tip, index tip
            landmark = hand[landmark_idx]
            points.append((landmark.x * frame_width, landmark.y * frame_height))

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x1, y1 = int(min(xs)), int(min(ys))
    x2, y2 = int(max(xs)), int(max(ys))
    return x1, y1, x2, y2


# ---------------------------------------------------------------------------
# STEP 3: The main application.
# ---------------------------------------------------------------------------
class InvisibilityCloakApp:
    def __init__(self):
        # --- Set up the body segmenter (figures out "person vs background") ---
        seg_options = mp_vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=SEGMENTER_MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            output_category_mask=False,
            output_confidence_masks=True,
        )
        self.segmenter = mp_vision.ImageSegmenter.create_from_options(seg_options)

        # --- Set up the hand landmarker (figures out hand/finger positions) ---
        hand_options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=HAND_MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)

        self.mask_smoother = MaskSmoother(alpha=MASK_SMOOTHING_ALPHA)

        self.background = None         # stored "empty room" frame
        self.invisible = False         # current cloak state
        self.open_palm_streak = 0      # consecutive frames seeing an open palm
        self.last_toggle_time = 0.0    # for the cooldown

        # State for the two-hand "frame a rectangle" feature. Unlike the
        # palm toggle, this is a LIVE-FOLLOWING gesture: the rectangle
        # tracks your hands every frame while you hold the shape, and
        # disappears the instant you stop.
        self.rect_smoother = RectSmoother(alpha=RECT_SMOOTHING_ALPHA)
        self.framed_rect = None         # (x1, y1, x2, y2) in pixel coords, or None
        self.hand_missing_streak = 0    # consecutive frames without a valid L-shape pair

        self.frame_timestamp_ms = 0    # MediaPipe VIDEO mode needs increasing timestamps

    # -- Capturing the background --------------------------------------
    def capture_background(self, cap: cv2.VideoCapture):
        """
        Grabs one clean frame to use as the "background" the cloak will
        reveal. We read a few frames and throw them away first, because
        many webcams need a moment to adjust exposure/white balance, and
        the very first frame or two often looks too dark or too bright.
        """
        print("[setup] Capturing background. Please step out of frame...")
        for countdown in (3, 2, 1):
            print(f"        Starting in {countdown}...")
            time.sleep(1)

        # Warm up the camera (let auto-exposure settle).
        for _ in range(10):
            cap.read()

        ok, frame = cap.read()
        if not ok:
            print("[ERROR] Could not read from webcam to capture background.")
            sys.exit(1)

        self.background = cv2.flip(frame, 1)  # flip for the same mirror view we'll use later
        print("[setup] Background captured! You can step back into frame now.")

    # -- Per-frame segmentation mask -------------------------------------
    def get_smoothed_mask(self, frame_rgb: np.ndarray) -> np.ndarray:
        """
        Runs the selfie segmentation model on the current frame and returns
        a smoothed float mask (values from 0.0 = definitely background,
        to 1.0 = definitely person), the same height/width as the frame.

        Quality notes (this matters for how "clean" the final cloak looks):
        - We remove noise using CONNECTED-COMPONENT AREA filtering, not
          erosion-based morphology. Erosion (the previous approach) deletes
          anything narrower than its kernel — which includes thin, real body
          parts like fingers or hair strands. Area filtering only removes
          small ISOLATED blobs, so a thin part that's still connected to your
          main silhouette survives untouched, while genuine stray noise specks
          in the background get dropped.
        - We then apply a gentle contrast curve so confidently-person and
          confidently-background pixels snap toward fully opaque/transparent,
          while only the genuinely uncertain boundary pixels stay blended.
        - Finally, a small blur anti-aliases just the edge, without smearing
          the whole interior of your silhouette.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.segmenter.segment_for_video(mp_image, self.frame_timestamp_ms)

        # confidence_masks[0] is the "person" channel: float32, 0..1 per pixel.
        raw_mask = result.confidence_masks[0].numpy_view()

        smoothed = self.mask_smoother.update(raw_mask)

        # Loosely threshold just to find connected blobs (this threshold is
        # intentionally low/generous -- it's only used to group pixels into
        # blobs, not to decide the final mask value).
        loose_binary = (smoothed > 0.15).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            loose_binary, connectivity=8
        )

        # Drop any blob smaller than this many pixels -- these are noise,
        # not real body parts. Real fingers/hair, even though thin, span
        # enough connected pixels along their length to clear this bar.
        min_blob_area = 150
        keep_mask = np.zeros_like(loose_binary)
        for label_id in range(1, num_labels):  # label 0 is background, skip it
            if stats[label_id, cv2.CC_STAT_AREA] >= min_blob_area:
                keep_mask[labels == label_id] = 1

        gated = smoothed * keep_mask.astype(np.float32)

        # Gently push confident pixels toward fully opaque/transparent while
        # leaving genuinely uncertain edge pixels blended.
        sharpness = 6.0
        contrasted = 1.0 / (1.0 + np.exp(-sharpness * (gated - SEGMENTATION_THRESHOLD)))

        # Light blur to anti-alias the boundary only.
        blurred = cv2.GaussianBlur(contrasted, (7, 7), 0)

        return np.clip(blurred, 0.0, 1.0)

    # -- Per-frame hand-gesture check -------------------------------------
    def check_gestures(self, frame_rgb: np.ndarray):
        """
        Runs hand landmark detection ONCE per frame and checks for both
        gestures this app understands:

        1. Open palm (one hand) -> toggles full-body invisibility on/off.
        2. Two hands held in an "L" / camera-framing shape, spread apart
           -> locks in a rectangular region to cloak, independent of the
           full-body toggle. Showing the same two-hand shape again while a
           region is already locked clears it.

        We deliberately run hand detection only once and reuse the result
        for both checks, rather than calling detect_for_video() twice per
        frame, since that would roughly halve our FPS for no benefit.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.hand_landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        hands = result.hand_landmarks or []

        self._check_open_palm_toggle(hands)
        self._check_two_hand_frame(hands, frame_rgb.shape[1], frame_rgb.shape[0])

    def _check_open_palm_toggle(self, hands):
        palm_seen_this_frame = any(is_open_palm(hand) for hand in hands)

        if palm_seen_this_frame:
            self.open_palm_streak += 1
        else:
            self.open_palm_streak = 0

        now = time.time()
        cooldown_elapsed = (now - self.last_toggle_time) > TOGGLE_COOLDOWN_SECONDS

        if self.open_palm_streak >= GESTURE_CONFIRM_FRAMES and cooldown_elapsed:
            self.invisible = not self.invisible
            self.last_toggle_time = now
            self.open_palm_streak = 0  # reset so we need a fresh gesture next time
            state = "ON (you are invisible)" if self.invisible else "OFF (you are visible)"
            print(f"[gesture] Open palm detected -> Invisibility {state}")

    def _check_two_hand_frame(self, hands, frame_width: int, frame_height: int):
        """
        LIVE-FOLLOWING behavior: as long as both hands are visible and held
        in the L/framing shape, the rectangle is recalculated every single
        frame from the current hand positions, so it moves with your hands
        in real time. If your hands disappear or stop forming the shape for
        more than MISSING_HAND_TOLERANCE_FRAMES frames in a row, the
        rectangle is cleared. The short tolerance window (rather than
        clearing on the very first missed frame) exists only to absorb a
        single bad detection frame -- it is NOT a toggle/lock and does not
        wait for any held gesture before reacting.
        """
        both_l_shaped = len(hands) >= 2 and all(is_l_shape_hand(h) for h in hands[:2])

        if both_l_shaped:
            self.hand_missing_streak = 0
            raw_rect = get_two_hand_frame_rect(hands[0], hands[1], frame_width, frame_height)
            x1, y1, x2, y2 = raw_rect
            if (x2 - x1) > 20 and (y2 - y1) > 20:
                # Valid, non-degenerate rectangle -- feed it to the smoother
                # so position updates are smooth rather than jittery.
                self.framed_rect = self.rect_smoother.update(raw_rect)
            # If degenerate (hands too close together), simply keep showing
            # the last good rectangle rather than collapsing it to nothing.
        else:
            self.hand_missing_streak += 1
            if self.hand_missing_streak > MISSING_HAND_TOLERANCE_FRAMES:
                self.framed_rect = self.rect_smoother.update(None)

    # -- Blending the cloak effect for a specific rectangular region -------
    def apply_region_cloak(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Like apply_cloak, but only applies the cloak effect inside
        self.framed_rect, leaving everything outside that rectangle
        untouched. This is what powers the "frame a box with your hands"
        feature -- only the boxed area gets the invisibility treatment,
        regardless of whether full-body invisibility is also on.
        """
        if self.framed_rect is None:
            return frame_bgr

        x1, y1, x2, y2 = self.framed_rect
        h, w = frame_bgr.shape[:2]
        # Clamp to frame bounds in case the rectangle was computed slightly
        # outside the visible frame (e.g. a hand near the very edge).
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return frame_bgr

        output = frame_bgr.copy()
        region_mask = mask[y1:y2, x1:x2, np.newaxis]
        output[y1:y2, x1:x2] = (
            frame_bgr[y1:y2, x1:x2] * (1 - region_mask)
            + self.background[y1:y2, x1:x2] * region_mask
        ).astype(np.uint8)
        return output

    # -- Blending the cloak effect ----------------------------------------
    def apply_cloak(self, frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Blends the live frame with the stored background using the mask
        as the blending weight. mask is 0..1 per pixel, where 1.0 means
        "fully replace with background" (i.e. this pixel is the person).

        This uses NumPy broadcasting to do the blend for the whole image
        in one vectorized operation instead of looping pixel-by-pixel,
        which is what makes this fast enough to run in real time.
        """
        mask_3ch = mask[:, :, np.newaxis]  # shape (H, W, 1) so it broadcasts over B,G,R
        output = (frame_bgr * (1 - mask_3ch) + self.background * mask_3ch).astype(np.uint8)
        return output

    # -- Main loop -----------------------------------------------------
    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)
        if not cap.isOpened():
            print(f"[ERROR] Could not open webcam at index {CAMERA_INDEX}.")
            print("        Try changing CAMERA_INDEX at the top of main.py to 1 or 2.")
            sys.exit(1)

        # Cap the capture resolution. Many webcams default to 1280x720 or
        # higher, but neither AI model gets more accurate at that size --
        # they just cost more compute time per frame. Capping this is one
        # of the single biggest, safest wins for FPS on a modest laptop.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_HEIGHT)

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(
            f"[setup] Requested {CAPTURE_WIDTH}x{CAPTURE_HEIGHT}, "
            f"webcam actually gave us {actual_width}x{actual_height}"
        )
        if actual_width > CAPTURE_WIDTH * 1.5:
            print(
                "[setup] NOTE: your webcam ignored the resolution request and is "
                "running larger than asked. This is a known quirk with some "
                "webcam drivers on Windows -- frames will be resized in software "
                "instead, which still helps FPS but less than a native low-res "
                "capture would."
            )

        self.capture_background(cap)

        prev_time = time.time()
        fps = 0.0

        print(
            "\n[ready] Open palm = toggle full invisibility | "
            "Hold both hands in an L-shape to live-frame a region (moves with "
            "your hands, vanishes when you lower them) | Q = quit\n"
        )

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("[ERROR] Lost connection to webcam.")
                    break

                # Force the frame down to our target resolution in software,
                # regardless of what the webcam driver actually gave us.
                # This guarantees the FPS benefit even on webcams/drivers that
                # silently ignore cap.set() resolution requests.
                if frame.shape[1] != CAPTURE_WIDTH or frame.shape[0] != CAPTURE_HEIGHT:
                    frame = cv2.resize(frame, (CAPTURE_WIDTH, CAPTURE_HEIGHT))

                frame = cv2.flip(frame, 1)  # mirror view, feels natural to the user
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                self.frame_timestamp_ms += 1  # must strictly increase for VIDEO mode

                # 1) Check both hand gestures (palm toggle + two-hand frame).
                self.check_gestures(frame_rgb)

                # 2) Compute the segmentation mask once if either feature
                #    needs it, then apply full-body cloak and/or the
                #    region-only cloak on top of that.
                needs_mask = self.invisible or (self.framed_rect is not None)
                if needs_mask:
                    mask = self.get_smoothed_mask(frame_rgb)
                else:
                    mask = None

                if self.invisible:
                    display_frame = self.apply_cloak(frame, mask)
                else:
                    display_frame = frame

                if self.framed_rect is not None:
                    display_frame = self.apply_region_cloak(display_frame, mask)
                    # Draw a thin outline so you can see exactly which area
                    # is currently framed.
                    x1, y1, x2, y2 = self.framed_rect
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                # 3) FPS counter.
                now = time.time()
                instantaneous_fps = 1.0 / max(now - prev_time, 1e-6)
                fps = 0.9 * fps + 0.1 * instantaneous_fps  # smooth the FPS readout too
                prev_time = now

                cv2.putText(
                    display_frame,
                    f"FPS: {fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                status_text = "INVISIBLE" if self.invisible else "VISIBLE"
                status_color = (0, 0, 255) if self.invisible else (0, 255, 0)
                cv2.putText(
                    display_frame,
                    f"Status: {status_text}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    status_color,
                    2,
                )
                if self.framed_rect is not None:
                    cv2.putText(
                        display_frame,
                        "Region cloak: ON",
                        (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2,
                    )
                cv2.putText(
                    display_frame,
                    "Open palm=toggle | Hold L-shape both hands=live-frame region | Q=quit",
                    (10, display_frame.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1,
                )

                cv2.imshow(WINDOW_NAME, display_frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[exit] Q pressed, shutting down.")
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.segmenter.close()
            self.hand_landmarker.close()


if __name__ == "__main__":
    ensure_models_downloaded()
    app = InvisibilityCloakApp()
    app.run()
