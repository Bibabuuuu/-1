"""Local, immutable route revisions for one X5 planning session. No code execution."""

from hashlib import sha256
from inspect import getsource

import skill_program
from hold_clearance import aside_route


def raise_then_shift(start, goal):
    high = (start[0], start[1], goal[2], start[3])
    return [high, goal]


def version(source):
    return sha256(source.encode("utf8")).hexdigest()


class Routes:
    """Published sources are read-only. Edits and new sources stay in this session."""

    def __init__(self):
        self._entries = {}
        self._seen = set()
        for name, function in (("direct", aside_route), ("raise_then_shift", raise_then_shift)):
            source = getsource(function)
            self._entries[name] = dict(
                name=name, source=source, version=version(source), mode="builtin", parent=None
            )

    def remember(self, source, expected, parent):
        """Install a checked, start/goal-relative function. Always recompute IK on the new observation."""
        if version(source) != expected:
            raise ValueError("技能摘要不符")
        name = "memory_" + expected[:12]
        if name in self._entries:
            if self._entries[name]["version"] != expected:
                raise ValueError("技能编号冲突")
            return name
        # A fixed world waypoint from an earlier scene must not be offered as a portable recipe.
        start = (-180.0, -260.0, 920.0, 0.0)
        goal = (-140.0, -230.0, 990.0, -25.0)
        base = skill_program.route(source, start, goal, size=4)
        if base[-1] != goal:
            raise ValueError("历史技能没有到达目标")
        for delta in ((17.0, 0.0, 0.0, 0.0), (0.0, -13.0, 0.0, 0.0), (0.0, 0.0, 23.0, 0.0)):

            def shift(p):
                return tuple(x + d for x, d in zip(p, delta))

            points = skill_program.route(source, shift(start), shift(goal), size=4)
            if len(base) != len(points) or any(
                abs(a - b) > 1e-6 for p, q in zip(base, points) for a, b in zip(shift(p), q)
            ):
                raise ValueError("历史技能含场景相关绝对路点")
        self._entries[name] = dict(name=name, source=source, version=expected, mode="memory", parent=parent)
        return name

    def read(self, name):
        if not isinstance(name, str) or name not in self._entries:
            raise ValueError("找不到技能，原版有 direct 和 raise_then_shift，可读本轮草稿")
        entry = self._entries[name]
        self._seen.add(entry["version"])
        return entry.copy()

    def draft(self, source, parent=None):
        if parent is not None and (not isinstance(parent, str) or parent not in self._seen):
            raise ValueError("修改副本前应读取该版本。新建技能可省略 parent")
        # Check syntax and the expression subset. Actual inputs are always reevaluated at preview.
        skill_program.route(source, (-180.0, -260.0, 920.0, 0.0), (-140.0, -230.0, 990.0, -25.0), size=4)
        rev = version(source)
        if any(e["version"] == rev for e in self._entries.values()):
            raise ValueError("源码与已有版本相同，可直接选用")
        name = "draft_" + rev[:12]
        if name in self._entries:
            raise ValueError("草稿编号冲突")
        entry = dict(
            name=name, source=source, version=rev, mode="new" if parent is None else "edited", parent=parent
        )
        self._entries[name] = entry
        return self.read(name)

    def expand(self, action, start):
        """Literal points need no named skill. The planner supplies its own end pose in either case."""
        if set(action) == {"points"}:
            if type(action["points"]) is not list or not 1 <= len(action["points"]) <= 16:
                raise ValueError("直接提交 1–16 个路点")
            points = [skill_program.point(p, 4) for p in action["points"]]
            return dict(mode="points", points=points)
        if set(action) != {"skill", "goal"} or not isinstance(action["skill"], str):
            raise ValueError("仅选择 points，或同时给定 skill 和 goal")
        entry = self._entries.get(action["skill"])
        if entry is None:
            raise ValueError("未知技能或草稿不属于当前会话")
        goal = skill_program.point(action["goal"], 4)
        points = skill_program.route(entry["source"], start, goal, size=4)
        if any(abs(a - b) > 1e-6 for a, b in zip(points[-1], goal)):
            raise ValueError("技能末点未到达自选目标")
        return {k: v for k, v in entry.items() if k != "source"} | dict(points=points)
