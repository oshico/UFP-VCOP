"""Hand-crafted descriptors of the lectures (M4 colour, M5 edges, M6 shape/LBP/HOG, MA Fourier).

HOG and LBP are written out in numpy, following the slides, and checked in tests/ against the
worked examples given there.
"""
import cv2
import numpy as np


# ---- HOG (M6 s.51-53) ---------------------------------------------------------------------
def orientation_votes(mag, ang):
    """Split each magnitude between the two nearest bins centred at 0, 20, ..., 160 degrees.

    Slide example: magnitude 88 at 105 degrees -> 66 to bin 100 and 22 to bin 120.
    Returns an array (..., 9). 180 degrees is the same direction as 0, so the bins wrap around.
    """
    pos = (ang % 180) / 20
    low = np.floor(pos).astype(int)
    w_high = pos - low
    votes = np.zeros(mag.shape + (9,), np.float32)
    np.put_along_axis(votes, (low % 9)[..., None], (mag * (1 - w_high))[..., None], -1)
    np.put_along_axis(votes, ((low + 1) % 9)[..., None], (mag * w_high)[..., None], -1)
    return votes


def gradients(img):
    """Per-pixel gradient magnitude/angle; in colour images, of the channel with largest gradient."""
    f = img.astype(np.float32)
    gx = cv2.filter2D(f, -1, np.float32([[-1, 0, 1]]))
    gy = cv2.filter2D(f, -1, np.float32([[-1], [0], [1]]))
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx))
    if img.ndim == 3:
        best = mag.argmax(-1)[..., None]
        mag, ang = (np.take_along_axis(a, best, -1)[..., 0] for a in (mag, ang))
    return mag, ang


def hog(img, cell=8):
    """9-bin histograms in 8x8 cells, 16x16 blocks (2x2 cells, stride 1 cell) with L2 norm.

    A 64x128 patch gives 7 x 15 x 36 = 3780 values, as in the slide.
    """
    h, w = img.shape[0] // cell, img.shape[1] // cell
    votes = orientation_votes(*gradients(img[:h * cell, :w * cell]))
    cells = votes.reshape(h, cell, w, cell, 9).sum((1, 3))
    blocks = np.concatenate([cells[:-1, :-1], cells[:-1, 1:], cells[1:, :-1], cells[1:, 1:]], -1)
    return (blocks / np.sqrt((blocks ** 2).sum(-1, keepdims=True) + 1.0)).ravel()


# ---- LBP (M6 s.50) ------------------------------------------------------------------------
# (dy, dx) of bits 0..7, clockwise from the top neighbour, exactly as numbered in the slide.
LBP_OFFSETS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def lbp_image(gray):
    """LBP code of every pixel. A bit is 1 when the centre is greater than that neighbour
    (convention of the slide, whose example gives 0x2E; many libraries use the opposite one)."""
    p = cv2.copyMakeBorder(gray, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    h, w = gray.shape
    code = np.zeros((h, w), np.uint8)
    for bit, (dy, dx) in enumerate(LBP_OFFSETS):
        code |= ((gray > p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]).astype(np.uint8) << bit)
    return code


def lbp_histogram(gray, grid=2):
    """256-bin LBP histogram in each cell of a grid x grid partition (keeps coarse position)."""
    code = lbp_image(gray)
    return np.concatenate([np.bincount(c.ravel(), minlength=256) / c.size
                           for row in np.array_split(code, grid, 0)
                           for c in np.array_split(row, grid, 1)])


# ---- Colour (M4 s.25-36, 82) and edges (M5 s.24-33) ----------------------------------------
def hsv_histogram(rgb):
    """Hue (18 bins), saturation (8) and value (8) histograms.

    Saturation is used as a mask for the hue histogram: the hue of near-grey pixels is noise.
    """
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    hue = np.bincount((h[s > 40] // 10).ravel(), minlength=18)[:18] / h.size
    return np.concatenate([hue, np.bincount(s.ravel() // 32, minlength=8) / s.size,
                           np.bincount(v.ravel() // 32, minlength=8) / v.size])


def edge_map(gray, t_high=150):
    """Canny with T_high = 2 T_low (hysteresis thresholds of M5 s.32)."""
    return (cv2.Canny(gray, t_high // 2, t_high) > 0).astype(np.uint8)


def grid_density(mask, grid=4):
    """Fraction of 1-pixels in each cell of a grid x grid partition."""
    return np.array([c.mean() for row in np.array_split(mask, grid, 0)
                     for c in np.array_split(row, grid, 1)])


# ---- Region descriptors of a binary mask (M6 s.15-39) --------------------------------------
SHAPE_NAMES = ["area", "cx", "cy", "perimeter", "compactness", "solidity", "components", "euler",
               "axis_ratio", "cos2a", "sin2a"] + [f"hu{i}" for i in range(1, 8)]


def shape_descriptors(mask):
    """Area, centroid, contour, topology, PCA orientation and Hu moments; zeros if no region."""
    out = np.zeros(len(SHAPE_NAMES))
    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] == 0:
        return out
    h, w = mask.shape
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = [c for c, hr in zip(contours, hierarchy[0]) if hr[3] < 0]     # no parent
    holes = len(contours) - len(outer)
    main = max(outer, key=cv2.contourArea)
    area, perimeter = cv2.contourArea(main), cv2.arcLength(main, True)
    hull = cv2.contourArea(cv2.convexHull(main))
    # PCA of the region pixels = eigenvectors of the matrix of second-order central moments
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    val, vec = np.linalg.eigh(cov)
    angle = np.arctan2(vec[1, 1], vec[0, 1])               # direction of the largest eigenvalue
    hu = cv2.HuMoments(m).ravel()
    out[:] = [m["m00"] / mask.size, m["m10"] / m["m00"] / w, m["m01"] / m["m00"] / h,
              perimeter / (h + w), perimeter ** 2 / max(area, 1), area / max(hull, 1),
              len(outer), len(outer) - holes,              # Euler number E = C - H (M6 s.26)
              np.sqrt(max(val[0], 0) / max(val[1], 1e-9)), np.cos(2 * angle), np.sin(2 * angle),
              *(-np.sign(hu) * np.log10(np.abs(hu) + 1e-12))]   # log: they span many decades
    return out


def temporal_spectrum(signal):
    """Magnitude of the 1-D DFT of a signal over time, without the DC term (MA s.7-9, 28).

    Repetitive actions (JumpingJack, PushUps) concentrate energy at their repetition rate.
    With 16 frames at stride 4 and 25 fps we sample at 6.25 Hz, so only movements below
    3.1 Hz are represented; faster ones suffer aliasing (sampling theorem, MA s.12).
    """
    return np.abs(np.fft.rfft(signal - signal.mean()))[1:] / len(signal)
