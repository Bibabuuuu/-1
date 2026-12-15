"""Check both X5 wrists against their own close frames. No image correction or gripper feedback."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from native_opening import box, pick, require
from robodojo_shoe_vision import rotation


def gradient(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.2)
    # Signed derivatives reject reversed edges. Reducing the influence of glare
    # retains the low-contrast seams on a dark or reflective surface.
    return np.clip(cv2.spatialGradient(gray), -120, 120).astype(np.float32).transpose(1, 2, 0).copy()


class EdgeReference:
    """Score several non-overlapping textured patches on the payload, excluding pads and outer background."""

    def __init__(self, image, width):
        require(image.shape == (480, 640, 3), "腕图尺寸与标定不符")
        src = gradient(image)
        r = 16
        # The wrist view has about five pixels/mm at the measured contact.
        half = int(min(155, width * 2270))
        pool = []
        for y in range(20, 461, 10):
            for x in range(320 - half + r, 321 + half - r, 8):
                patch = np.ascontiguousarray(src[y - r : y + r, x - r : x + r])
                features = patch.reshape(-1, 2)
                lo, hi = np.linalg.eigvalsh(features.T @ features / len(features))
                if hi > 70 and lo > 5:
                    pool.append((float(lo**0.6 * hi**0.4), x, y, patch))
        self.regions = []
        for score, x, y, patch in sorted(pool, key=lambda a: -a[0]):
            if any(abs(x - a) < 30 and abs(y - b) < 30 for a, b, _ in self.regions):
                continue
            self.regions.append((x, y, patch))
            if len(self.regions) == 12:
                break
        require(len(self.regions) >= 3, "夹指间缺少三个分离的纹理区，保持并停止")

    def measure(self, image):
        return self._patches(image, local_peak=False)

    def _patches(self, image, *, local_peak):
        edge = gradient(image)
        # A straight seam has many equivalent matches along its tangent.
        # Vote on both components together before locating individual patches.
        edge = cv2.copyMakeBorder(edge, 19, 19, 0, 0, cv2.BORDER_CONSTANT)
        scores = np.stack(
            [
                cv2.matchTemplate(edge[y - 16 : y + 54, x - 35 : x + 35], template, cv2.TM_CCORR_NORMED)
                for x, y, template in self.regions
            ]
        )
        confidence = scores.max((1, 2))
        weights = np.maximum(confidence - 0.5, 0)
        combined = (scores * weights[:, None, None]).sum(0)
        j, i = np.unravel_index(combined.argmax(), combined.shape)
        votes = []
        for score, peak in zip(scores, confidence):
            if peak >= 0.65:
                x0, y0 = max(0, i - 2), max(0, j - 2)
                _, local, _, (a, b) = cv2.minMaxLoc(score[y0 : j + 3, x0 : i + 3])
                if (local if local_peak else score[j, i]) >= max(0.55, peak - 0.14):
                    votes.append([x0 + a - 19, y0 + b - 19])
        require(
            len(votes) >= max(3, 0.33 * len(self.regions)),
            f"腕部纹理区域匹配不足 {len(votes)}/{len(self.regions)}",
        )
        vec = np.array(votes)
        delta = np.linalg.norm(vec, axis=1)
        mid, high = np.percentile(delta, (50, 90))
        require(mid <= 5 and high <= 12, f"腕部区域相对位移过大 {mid:.1f}/{high:.1f} px")
        return dict(
            method="patch_gradients",
            regions=len(self.regions),
            matched=len(votes),
            median_px=round(float(mid), 3),
            p90_px=round(float(high), 3),
        )


def coherent_rows(y, x):
    """Fit a line to a spatially extended consensus. Rank by support, never by closeness to zero."""
    if len(x) < 2:
        return np.zeros(len(x), bool)
    dy, dx = y[:, None] - y, x[:, None] - x
    a, b = np.where(dy >= 72)
    if not len(a):
        return np.zeros(len(x), bool)
    slope = dx[a, b] / dy[a, b]
    offset = x[a] - slope * y[a]
    residual = abs(x - slope[:, None] * y - offset[:, None])
    ok = residual <= 3.0
    span = np.max(np.where(ok, y, 0), axis=1) - np.min(np.where(ok, y, 1000), axis=1)
    best = np.argmax(ok.sum(1) + span / 480.0 - np.minimum(residual, 3.0).mean(1) / 20.0)
    return ok[best]


class CarReference(EdgeReference):
    """Constrain shiny roof patches with an independent, long contour on at least one visible side."""

    @staticmethod
    def signal(image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.Sobel(cv2.GaussianBlur(gray, (5, 5), 1.0), cv2.CV_32F, 1, 0)

    def __init__(self, image, width):
        super().__init__(image, width)
        sig = self.signal(image)
        half = int(width * 2500)
        self.bands = {}
        h, w = sig.shape
        for side in (-1, 1):
            patches = []
            center = w // 2 + side * half
            for y in range(26, h - 82, 24):
                strip = sig[y - 8 : y + 8].mean(0)
                low, high = center - 58, center + 58
                x = low + int(np.abs(strip[low:high]).argmax())
                if abs(strip[x]) < 32 or x < 45 or x + 46 > w:
                    continue
                patches.append((y, x, strip[None, x - 13 : x + 14].copy()))
            if not patches:
                continue
            valid = coherent_rows(np.array([p[0] for p in patches]), np.array([p[1] for p in patches]))
            self.bands[side] = [p for p, v in zip(patches, valid) if v]

    def measure(self, image):
        # A common displacement has already been selected from all patches.
        # Permit each patch's own peak within the same two-pixel neighbourhood
        # only in conjunction with the independent side evidence below.
        result = self._patches(image, local_peak=True)
        sig = self.signal(image)
        stats = {}
        for side, bands in self.bands.items():
            data = []
            for y, x, ref in bands:
                line = sig[y - 8 : y + 8, x - 45 : x + 46].mean(0, keepdims=True)
                scores = cv2.matchTemplate(line, ref, cv2.TM_CCORR_NORMED)[0]
                i = scores.argmax()
                if scores[i] >= 0.65:
                    data.append([y, int(i) - 32])
            if len(data) < 8:
                continue
            y, d = np.asarray(data).T
            selected = coherent_rows(y, d)
            if selected.sum() < 8 or np.ptp(y[selected]) < 216:
                continue
            med, p90 = np.percentile(abs(d[selected]), [50, 90])
            require(med <= 5 and p90 <= 12, f"车身侧边相对位移过大 {med:.1f}/{p90:.1f} px")
            stats["left" if side < 0 else "right"] = dict(
                rows=int(selected.sum()),
                span_px=int(np.ptp(y[selected])),
                median_px=round(float(med), 3),
                p90_px=round(float(p90), 3),
            )
        require(stats, "小车两侧都缺少连续轮廓，不能确认夹持")
        return dict(result, method="patches_and_contours", contours=stats)


@dataclass
class Grasp(pick.Hold):
    """Keeps the measured wrist-relative contact and the visible object axes separately."""

    shape: object = None
    edges: object = None
    check_car_sides: bool = False

    def attach(self, obs):
        arm = box.Arm.read(obs, self.arm.name)
        self.grip_width = arm.width
        self.measured_at_close = arm.pose.copy()
        self.anchor = self.image(obs).copy()
        if self.item == "car" and self.check_car_sides:
            self.edges = CarReference(self.anchor, self.grip_width)
        elif self.item in ("car", "electric_toothbrush"):
            self.edges = EdgeReference(self.anchor, self.grip_width)
        return self.verify_grip(obs)

    def verify_grip(self, obs):
        arm = box.Arm.read(obs, self.arm.name)
        lo, hi = pick.WIDTH_MM[self.item]
        require(
            lo < 1000 * arm.width < hi and abs(self.grip_width - arm.width) <= 0.0015,
            f"{self.arm.name} {self.item} 持物开度异常 {1000 * arm.width:.2f} mm",
        )
        image = self.image(obs)
        if self.edges is not None:
            return self.edges.measure(image)
        return pick.wrist_lock(self.anchor, image)

    def load_at(self, poses):
        """Nominal object frame at one or multiple wrist poses."""
        base = self.prepared[0] if self.measured_at_close is None else self.measured_at_close
        poses = np.asarray(poses)
        delta = Rotation.from_quat(poses[..., 3:], scalar_first=True) * rotation(base).inv()
        return poses[..., :3] + delta.apply(self.shape.center - base[:3]), delta * self.shape.frame
