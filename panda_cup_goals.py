"""Versioned placement goals received by the local cup executor."""
from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, SimpleQueue
import re
import sys
from threading import Thread


CUP_NAMES = {"red": "red", "green": "green", "红杯": "red", "绿杯": "green"}
PAD_NAMES = {"primary": "primary", "backup": "backup", "主位": "primary", "备用位": "backup"}
UPDATE_CLAUSE = re.compile(
    r"(?:把|将)?(红杯|绿杯|red|green)\s*(?:=|改放到?|移到|放到?)\s*(备用位|主位|primary|backup)"
)
SWAP_INSTRUCTION = "把红杯改放到备用位，把绿杯改放到主位"


@dataclass(frozen=True)
class Goal:
    destination: str
    version: int


class CupGoals:
    def __init__(self, *, listen=False, redirect_phase=None):
        self.goals = {"red": Goal("primary", 0), "green": Goal("backup", 0)}
        self.finished = set()
        self.version = 0
        self.listen = listen
        self.redirect_phase = redirect_phase
        self.inbox = SimpleQueue()
        if listen:
            Thread(target=self.read_stdin, daemon=True).start()

    def read_stdin(self):
        for line in sys.stdin:
            if line.strip():
                self.inbox.put((line.strip(), "stdin"))

    def accept(self, instruction):
        updates = {}
        for clause in re.split(r"[,，;；]", instruction.strip().rstrip("。.!")):
            matched = UPDATE_CLAUSE.fullmatch(clause.strip())
            if matched is None:
                raise ValueError("instruction needs an identified cup and an allowed destination")
            cup, pad = matched.groups()
            key = CUP_NAMES[cup]
            if key in updates or key in self.finished:
                raise ValueError("instruction repeats a cup or changes an already placed cup")
            updates[key] = PAD_NAMES[pad]
        proposed = {key: goal.destination for key, goal in self.goals.items()} | updates
        if len(set(proposed.values())) != len(proposed):
            raise ValueError("cups cannot share the same single-cup destination")

        changed = {key: pad for key, pad in updates.items() if pad != self.goals[key].destination}
        if changed:
            self.version += 1
            self.goals.update({key: Goal(pad, self.version) for key, pad in changed.items()})
        return changed

    def poll(self, phase, cup):
        if cup == "red" and self.redirect_phase == phase:
            self.redirect_phase = None
            self.inbox.put((SWAP_INSTRUCTION, "replay"))
        while True:
            try:
                instruction, source = self.inbox.get_nowait()
            except Empty:
                return
            fields = {"instruction": instruction, "source": source, "phase": phase, "active_cup": cup}
            try:
                changed = self.accept(instruction)
            except ValueError as error:
                yield "instruction_rejected", {**fields, "reason": str(error)}
            else:
                yield "instruction_accepted", {**fields, "changes": changed, "goal_version": self.version}
