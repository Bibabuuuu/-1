"""Rebuild the portable X5 experience records from frozen inputs and audited outcomes. Offline only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from action_memory import restore, freeze
from check_packing import persist_episode, summarize
from experience_seed import history
from native_opening import require, ASSETS, BASE
from pack_experience import packing_view
from robodojo_experience import Book, fingerprint
from withdraw_proposal import read


def key(row):
    return row["evidence"]["identity"]


def export(base, memory):
    """The first fourteen sources predate packing. The following eight append one trace each."""
    data = Book(memory).snapshot()
    require(not data["skipped"], "unreadable source")
    table = {key(r): r for r in data["records"]}
    original = {key(r): r for r in history()}
    runs = sorted(p for p in base.glob("live*") if (p / "task.json").is_file())
    require(len(runs) == 8, "expected the eight audited development episodes")
    before = restore(runs[0] / "memory.json")["snapshot"]
    boot = {key(r): r for r in before["records"]}
    require(
        len(original) == 13 and len(boot) == 14 and all(boot.get(k) == v for k, v in original.items()),
        "starting library differs",
    )
    (prior,) = boot.keys() - original.keys()
    first = boot[prior]["evidence"]
    audit = read(base.parent / "memory-20261215" / "native0" / "verified-run.json")
    require(
        fingerprint(audit) == first["audit_sha256"] and prior == audit["hashes"]["actions.jsonl"],
        "wrong opening source",
    )
    ids = set(boot)
    for folder in runs:
        frozen = restore(folder / "memory.json")
        result = read(folder / "verified-run.json")
        previous = frozen["snapshot"]["records"]
        require(
            frozen["mode"] == "on"
            and frozen["sha256"] == result["source_snapshot"]
            and {key(r) for r in previous} == ids,
            "leaked or missing experience at " + folder.name,
        )
        rim = read(folder / "input.json")["context"]["observation"]["box"]["box_rim_px"]
        row = summarize(result, rim, previous)
        require(key(row) not in ids and key(row) in table, "repeated or unpublished trace")
        # Check without writing to the operator's book, including the first mixed-outcome record.
        with TemporaryDirectory() as temp:
            test = Book(temp)
            test.append(table[key(row)])
            require(not persist_episode(test, row, result), "summary differs from stored identity")
        ids.add(key(row))
    require(all(table.get(k) == v for k, v in boot.items()), "original episode changed")
    data = dict(format=1, records=[table[k] for k in sorted(ids)], skipped=[])
    view = packing_view(data, base)
    # Bundle the supplemental contact notes as a separate view. No telemetry, scene images or paths to replay.
    extra = [r for r in data["records"] if key(r) not in original]
    require(len(extra) == 9 and not any(r["skills"] for r in extra), "unexpected portable entry")
    updates = {
        key(r): r["facts"]
        for r in view["records"]
        if key(r) not in original and table[key(r)]["facts"] != r["facts"]
    }
    return dict(
        format=1,
        robot="arx_x5",
        records=extra,
        supplemental_facts=updates,
        book_sha256=fingerprint(data),
        view_sha256=fingerprint(view),
    )


def probe(archive):
    """Start a fresh book with no access to original per-trial camera logs for retrieval."""
    from check_box_move import snapshot
    from pack_experience import bootstrap_packing
    from pack_session import session, PACKING_REVISION

    with TemporaryDirectory() as temp:
        root = Path(temp)
        first, data = bootstrap_packing(root / "memory", root / "no-runs")
        second, again = bootstrap_packing(root / "memory", root / "no-runs")
        require(first == 22 and second == 0 and data == again, "duplicate or missing episodes")
        require(fingerprint(Book(root / "memory").snapshot()) == archive["book_sha256"], "local book differs")
        require(fingerprint(data) == archive["view_sha256"], "retrieval differs without original clip archive")
        (champion,) = [r for r in archive["records"] if any(f["topic"] == "whole_task" for f in r["facts"])]
        prefix = key(champion)[:12] + "-"
        got = []
        for seed in range(3):
            c, _ = snapshot(BASE / "console-logs", ASSETS, seed)
            c.actions_sent = c.ik_count = 0
            c.phase_name = "planner"
            c.hold = c.lease = c.dispatch = c.permit = None
            c.enlarged_vote = c.inner_face = True
            c.packing_revision = PACKING_REVISION
            _, tools, d = session(c, 0, freeze(data, "on"))
            shown = d["context"]["memory"]["entries"]
            selected = tools.invoke("recall", dict(item="shoe", purpose="packing"))["entries"]
            visible = [e["id"] for e in shown if e["id"].startswith(prefix)]
            shoe = [e["id"] for e in selected if e["id"].startswith(prefix)]
            require(
                len(set(visible)) == len(champion["facts"])
                and len(set(shoe)) == 3
                and c.actions_sent == c.step == 0,
                "seed-specific retrieval failed",
            )
            _, _, off = session(c, 0, freeze(dict(format=1, records=[], skipped=[]), "off"))
            require(not off["context"]["memory"]["entries"] and c.actions_sent == 0, "off control leaked history")
            got.append(dict(seed=seed, initial=visible, shoe_query=shoe, commands=c.actions_sent))
        return dict(first=first, duplicate=second, without_history=0, requests=0, seeds=got)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--memory", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check-reload", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = export(args.base, args.memory)
    raw = (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    if args.out.exists():
        require(args.out.read_bytes() == raw, "different existing bundle")
    else:
        with args.out.open("xb") as f:
            f.write(raw)
    print("verified", len(result["records"]), sha256(raw).hexdigest(), flush=True)
    if args.check_reload:
        report = probe(result)
        args.check_reload.write_bytes((json.dumps(report, indent=2) + "\n").encode())
        print(
            "verified reload", report["first"], report["duplicate"], [len(s["initial"]) for s in report["seeds"]]
        )
