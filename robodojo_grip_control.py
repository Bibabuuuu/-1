"""Step-synchronous grip decisions for staged shoe motions in the simulator."""
from collections import deque
from dataclasses import dataclass
import math

from robodojo_slip import LIMITS, RollingGrip


@dataclass(frozen=True)
class GripDecision:
    level: str
    rate: int
    trend: str
    reason: str


def aligned(first, second):
    if first is None or second is None:
        return False
    a, b = math.hypot(*first), math.hypot(*second)
    return min(a, b) >= 1 and sum(x*y for x, y in zip(first, second)) >= .8*a*b


class GripGovernor:
    """Own the last observed step. Never depend on display latency or future samples."""
    def __init__(self, step, rgb, width, z):
        self.vision = RollingGrip()
        self.closed = self.step = step
        self.z = z
        self.widths = deque([width], maxlen=6)
        self.vision.measure(step, rgb, step)
        self.quiet = self.pulses = self.narrow = self.lost = 0
        self.caution = -100
        self.slow_since = None
        self.suspect = False
        self.rate = 100
        self.max_rate = 100
        self.last = GripDecision("base", 100, "合爪首帧", "等待试抬")

    def verified(self, cap=40):
        if self.suspect:
            raise ValueError("疑似脱夹，不能自动恢复运动")
        self.max_rate = self.rate = cap
        self.pulses = self.narrow = self.lost = 0
        self.caution = self.step
        self.slow_since = self.step

    def observe(self, step, rgb, width, z, track, mode):
        reading, _ = self.vision.measure(step, rgb, self.closed)
        decision = self.evaluate(step, reading, width, 1000*(z-self.z), track, mode)
        self.last = decision
        if mode in {"lift", "carry", "lower"}:
            self.rate = min(self.max_rate, decision.rate)
        return decision

    def evaluate(self, step, reading, width, rise, track, mode):
        gap = step != self.step + 1
        self.step = step
        self.widths.append(width)
        if width is not None and math.isfinite(width) and width <= 2.:
            self.suspect = True
        if self.suspect:
            return GripDecision("loss", 0, "可能脱夹", "保持闭爪，中止搬运并核对落点")
        windows = reading.get("windows", {})
        one, five, ten = (windows.get(str(i), {}) for i in (1, 5, 10))
        if (gap or not math.isfinite(rise) or any(v is None or not math.isfinite(v) for v in self.widths)
                or one.get("start") != step-1 or one.get("status") not in {"quiet", "watch", "change"}):
            self.quiet = self.pulses = self.narrow = self.lost = 0
            self.widths.clear()
            self.widths.append(width)
            return GripDecision("missing", 0, "观测不连续", "缺少连续腕图或开度")
        widths = list(self.widths)
        rates = [a-b for a, b in zip(widths, widths[1:])]
        delta = widths[-1] - widths[0] if len(widths) == 6 else 0.
        a, b, c = reading.get("trend", (None,)*3)
        early, mid, now = (math.hypot(*v) if v is not None else 0. for v in (a, b, c))
        same = aligned(b, c)
        fading = same and now <= .75 * mid
        growing = same and now >= 1.35 * mid
        continuing = (same and not fading and aligned(a, b) and aligned(a, c)
                      and mid >= early*.75 and early+mid+now >= 5)
        pulse, strong = one["status"] == "change", five.get("status") == "change"
        broad = (ten.get("status") in {"quiet", "watch", "change"}
                 and (ten["edge"] >= .5*LIMITS[10][1] or ten["coarse"] >= .5*LIMITS[10][0]))
        widening = delta >= .1 and sum(d <= -.01 for d in rates) >= 4
        loose = widening and (pulse or strong or now >= 1)
        narrowing = (step-self.closed >= 10 and rise >= 15 and delta <= -.20
                     and sum(d >= .01 for d in rates) >= 3 and rates[-1] >= .05
                     and (pulse or strong or now >= 2.5))
        self.narrow = self.narrow+1 if narrowing else 0
        self.pulses = self.pulses+1 if pulse else 0
        self.lost = self.lost+1 if track.get("status") == "unobserved" else 0
        recent_quiet = (reading.get("status") == "quiet" and one["status"] == "quiet"
                        and one["edge"] < 18 and one["coarse"] < 18
                        and five.get("status") == "quiet" and abs(rates[-1]) < .5
                        and not widening and not same and now < 2.5)
        prior_quiet = self.quiet
        self.quiet = self.quiet+1 if recent_quiet else 0
        trend = ("同向减弱" if fading else "同向加快" if growing else "持续同向" if same else
                 "短时突变" if pulse else "近期有变化" if strong else "局部移动" if now >= 1 else
                 "单项变化" if reading.get("status") == "watch" else "近期平稳")
        down = track.get("downward_evidence", False)
        old_shift = track.get("status") == "slipping"
        spike = pulse and strong and (now >= 5 or loose or down)
        # Width narrowing can also be seating. A single hit alone is not a drop.
        if delta >= 5 and (pulse or strong):
            self.suspect = True
        if self.suspect:
            return GripDecision("loss", 0, "可能脱夹", "保持闭爪，中止搬运并核对落点")
        if (width <= 10 or self.narrow >= 2 or track.get("stays_at_support")
                or (down and (pulse or (strong and not fading) or growing))):
            return GripDecision("hold", 0, "连续收窄" if self.narrow >= 2 else trend,
                                "开度或支撑证据异常，暂停搬运")
        if self.lost >= 2:
            return GripDecision("verify", 0, trend, "跟踪丢失，重新识别鞋面")
        if self.pulses >= 3 or (spike and (prior_quiet >= 3 or loose or mode in {"carry", "lower"})):
            return GripDecision("hold", 0, trend, "鞋面突然加剧，保持闭爪")
        sustained = (continuing or (growing and now >= 3 and mid >= 1.5)) and (strong or broad or loose or down)
        if sustained:
            # A five-step window includes pre-braking motion. Allow only a few short,
            # continuously observed samples, and only in free space.
            reacting = self.slow_since is None or step-self.slow_since < 3
            if not (mode == "carry" and reacting and now < 5 and not (
                    pulse or narrowing or loose or down or old_shift or self.lost)):
                return GripDecision("hold", 0, trend, "减速后仍持续偏移或有其他风险证据")
        if mode == "lower" and (pulse or strong or same or loose or old_shift or narrowing):
            return GripDecision("hold", 0, trend, "箱内鞋姿变化，先核对位置和剩余间隙")
        if old_shift and (track.get("rotation_evidence") or down or not track.get("moved_from_table")):
            return GripDecision("hold", 0, trend, "累计偏移过大，复核夹持姿态")
        if old_shift and self.quiet >= 3:
            return GripDecision("verify", 0, trend, "累计偏移已趋稳，更新夹持参考")
        if (sustained or narrowing or loose or pulse or (strong and not fading) or old_shift or self.lost
                or (same and not fading and (broad or now >= 2.5 or continuing))):
            self.caution = step
        if step-self.caution <= 2:
            if self.slow_since is None:
                self.slow_since = step
            return GripDecision("slow", 40, "夹指收窄" if narrowing else trend, "减速并逐步核对")
        self.slow_since = None
        if same or reading.get("status") == "watch" or now >= 2.5 or widening:
            return GripDecision("mild", 70, trend, "缩短动作并观察")
        return GripDecision("normal", 100, trend, "保持当前允许的速度")


def paced_targets(start, initial, path, commands, governor):
    """Advance on the accepted joint polyline, reading the new rate after each observation.

    Return the number of complete *original* waypoints, independently of the
    number of physics actions sent. A resumed route starts at the first
    unfinished waypoint.
    """
    import numpy as np
    from robodojo_shoe_vision import rotation

    if len(commands) != len(path):
        raise ValueError("预演路点与关节数量不一致")
    # Integer percentages avoid a final duplicate movement from float roundoff.
    progress = 0
    while progress < len(path)*100:
        if governor.rate not in (40, 70, 100):
            raise ValueError("持鞋状态未复核，禁止继续运动")
        progress = min(progress + governor.rate, len(path)*100)
        index, fraction = divmod(progress, 100)
        if not fraction:
            yield path[index-1], commands[index-1], index, False
            continue
        t = fraction / 100.
        base = np.asarray(start if not index else path[index-1], dtype=float)
        goal = np.asarray(path[index], dtype=float)
        attitude = rotation(base)
        delta = attitude.inv() * rotation(goal)
        turn = attitude * (delta ** t)
        point = np.r_[base[:3] + t*(goal[:3]-base[:3]), turn.as_quat(scalar_first=True)]
        a = np.asarray(initial if not index else commands[index-1], dtype=float)
        joint = a + t*(np.asarray(commands[index], dtype=float)-a)
        yield point, joint.tolist(), index, True
