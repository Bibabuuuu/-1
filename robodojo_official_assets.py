"""Fetch the official assets used by saved ARX X5 randomized packing episodes."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote
from urllib.request import Request, urlopen

REPOSITORY = "RoboDojo-Benchmark/RoboDojo"
REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
TASK = "pack_objects_into_box_random"
CATALOG = f"https://huggingface.co/api/datasets/{REPOSITORY}/tree/{REVISION}/"
OFFICIAL = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/"
MIRRORS = (
    f"https://www.modelscope.cn/datasets/{REPOSITORY}/resolve/master/",
    f"https://hf-mirror.com/datasets/{REPOSITORY}/resolve/{REVISION}/",
    OFFICIAL,
)


def request(url):
    return urlopen(Request(url, headers={"User-Agent": "RUA-RoboDojo-Assets/1"}), timeout=35)


def catalog(directory):
    with request(CATALOG + quote(directory) + "?recursive=true") as response:
        if 'rel="next"' in response.headers.get("Link", ""):
            raise RuntimeError(f"Catalog is paginated for {directory}")
        return [row for row in json.load(response) if row["type"] == "file"]


def make_manifest(seeds, episodes):
    layouts = [
        f"Assets/Eval_Layout/RoboDojo/arx_x5/{seed}/{TASK}_{episode}.json"
        for seed in seeds for episode in range(episodes)
    ]
    directories = {"Assets/Robots/x5"}
    background = set()
    files = {}

    def load_layout(path):
        with request(OFFICIAL + path) as response:
            data = response.read()
        return path, data, json.loads(data)

    with ThreadPoolExecutor(5) as pool:
        for path, data, layout in pool.map(load_layout, layouts):
            files[path] = {"path": path, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for group in ("Rigid", "Geometry", "Clutter", "Articulation", "Deformable", "Garment", "Fluid"):
                for entries in layout.get(group, {}).values():
                    for entry in entries:
                        directories.add(f"Assets/Object/RoboDojo/{group}/{entry['category']}/{entry['category_idx']:05d}")
            directories.add(f"Assets/Room/{layout['Room']['default']}")
            directories.add(f"Assets/Material/{layout['Table']['default']}")
            directories.add(f"Assets/Material/{layout['Ground']['materials']['default']}")
            background.add(f"Assets/Background/{layout['Background']['category_name']}")

        groups = list(pool.map(catalog, sorted(directories)))
        groups.append([row for row in catalog("Assets/Background") if row["path"] in background])
        for group in groups:
            if not group:
                raise RuntimeError("An official asset directory is empty")
            for row in group:
                path = row["path"]
                lfs = row.get("lfs")
                files[path] = {"path": path, "size": row["size"], "sha256": lfs["oid"]} if lfs else {
                    "path": path, "size": row["size"], "git_blob": row["oid"]
                }
    if not background.issubset(files):
        raise RuntimeError(f"Incomplete background catalog: {sorted(background - files.keys())}")
    return {"revision": REVISION, "task": TASK, "seeds": seeds, "episodes": episodes,
            "files": sorted(files.values(), key=lambda row: row["path"])}


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    with path.open("rb") as stream:
        if "sha256" in entry:
            return hashlib.file_digest(stream, "sha256").hexdigest() == entry["sha256"]
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest() == entry["git_blob"]


def fetch(root, entry):
    relative = PurePosixPath(entry["path"])
    if not relative.parts or relative.parts[0] != "Assets" or ".." in relative.parts:
        raise ValueError(f"Invalid asset path: {relative}")
    target = root.joinpath(*relative.parts)
    if matches(target, entry):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    for mirror in MIRRORS:
        try:
            with request(mirror + quote(relative.as_posix())) as response, partial.open("wb") as stream:
                shutil.copyfileobj(response, stream, length=1024 * 1024)
            if matches(partial, entry):
                partial.replace(target)
                print(f"{entry['size']:>11,d} {relative}", flush=True)
                return
            print(f"Checksum mismatch from {mirror} for {relative}", flush=True)
        except OSError as error:
            print(f"Could not fetch {relative} from {mirror}: {error}", flush=True)
    raise RuntimeError(f"Cannot fetch verified official asset: {relative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--seed", type=int, choices=range(3), action="append")
    manifest.add_argument("--episodes", type=int, choices=range(1, 26), default=1)
    manifest.add_argument("path", type=Path)
    download = commands.add_parser("fetch")
    download.add_argument("path", type=Path)
    download.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "manifest":
        result = make_manifest(sorted(set(args.seed or [0])), args.episodes)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        result = json.loads(args.path.read_text(encoding="utf-8"))
        if result["revision"] != REVISION or result["task"] != TASK:
            raise ValueError("Asset manifest does not match the pinned task and revision")
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda entry: fetch(args.root, entry), result["files"]))
    print(f"{len(result['files'])} files, {sum(row['size'] for row in result['files']) / 2**20:.1f} MiB")


if __name__ == "__main__":
    main()
