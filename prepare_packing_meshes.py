"""Convert the four selected RoboDojo USDZ assets at their original size."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import coacd
import fast_simplification
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

REVISION = "7289160159f99f9a65d3dc56921b053e14676326"
DATASET = "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo"
OBJECTS = {
    "toy_car": ("car", 3),
    "hammer": ("hammer", 8),
    "toothbrush": ("electric_toothbrush", 6),
    "shoe": ("shoe", 15),
}


def read_mesh(stage, path):
    prim = stage.GetPrimAtPath(path)
    mesh = UsdGeom.Mesh(prim)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ transform[:3, :3] + transform[3, :3]
    vertices *= UsdGeom.GetStageMetersPerUnit(stage)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    if np.all(counts == 3):
        faces = indices.reshape(-1, 3)
    else:
        polygons = np.split(indices, np.cumsum(counts)[:-1])
        faces = np.array([(p[0], p[i], p[i + 1]) for p in polygons for i in range(1, len(p) - 1)])
    left_handed = mesh.GetOrientationAttr().Get() == "leftHanded"
    if left_handed != (np.linalg.det(transform[:3, :3]) < 0):
        faces = faces[:, ::-1]
    return vertices, faces


def asset_front_axis(metadata):
    checkpoint = metadata["active"].get("functional", {}).get("checkpoint")
    return (Rotation.from_quat(checkpoint["frame"][0][3:], scalar_first=True).apply([1, 0, 0])
            if checkpoint else np.array([-1, 0, 0]))


def to_table_frame(metadata):
    places = metadata["active"]["place"]
    pose = next(iter(places.values()))["orientation"]
    stable = Rotation.from_quat(pose, scalar_first=True)
    forward = stable.apply(asset_front_axis(metadata))
    return Rotation.from_euler("z", -np.arctan2(forward[1], forward[0])) * stable


def compact(points, faces, target_faces, resolution):
    welded, remap = np.unique(np.round(points / resolution).astype(np.int32), axis=0, return_inverse=True)
    points = welded.astype(float) * resolution
    faces = remap[faces]
    unique = (faces[:, 0] != faces[:, 1]) & (faces[:, 0] != faces[:, 2]) & (faces[:, 1] != faces[:, 2])
    points, faces = np.ascontiguousarray(points), np.ascontiguousarray(faces[unique], dtype=np.int32)
    if len(faces) > target_faces:
        points, faces = fast_simplification.simplify(points, faces, target_count=target_faces)
    return points, faces


def convex_mesh(points):
    hull = ConvexHull(points)
    vertices = points[hull.vertices]
    index = np.empty(len(points), dtype=int)
    index[hull.vertices] = np.arange(len(vertices))
    faces = index[hull.simplices]
    a, b, c = vertices[faces].transpose(1, 0, 2)
    invert = np.einsum("ij,ij->i", np.cross(b - a, c - a), a - vertices.mean(axis=0)) < 0
    faces[invert] = faces[invert, ::-1]
    return vertices, faces


def save_obj(path, points, faces):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write("# Derived from the RoboDojo dataset, see manifest.json\n")
        np.savetxt(stream, points, fmt="v %.7f %.7f %.7f")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def convert(name, source, output):
    category, index = OBJECTS[name]
    metadata = json.loads((source / f"{name}_metadata.json").read_text(encoding="utf-8"))
    stage = Usd.Stage.Open(str(source / f"{name}.usdz"))
    visual, faces = read_mesh(stage, "/root/visual/model")
    collision, collision_faces = read_mesh(stage, "/root/collision/model")
    transform = to_table_frame(metadata)
    rotated = transform.apply(visual)
    minimum, maximum = rotated.min(axis=0), rotated.max(axis=0)
    center = (minimum + maximum) / 2
    visual = rotated - center
    collision = transform.apply(collision) - center
    half_size = (maximum - minimum) / 2
    visual, faces = compact(visual, faces, 8500, .000018)
    visual_name = f"{name}.obj"
    save_obj(output / visual_name, visual, faces)
    shape_api = UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath("/root/collision/model"))
    original = shape_api.GetApproximationAttr().Get()
    if original == "convexHull":
        parts = [convex_mesh(collision)]
    else:
        points, triangles = compact(collision, collision_faces, 4800, .00003)
        parts = coacd.run_coacd(coacd.Mesh(points, triangles), threshold=.075, max_convex_hull=10,
                                preprocess_mode="on", preprocess_resolution=36, resolution=1400,
                                mcts_nodes=12, mcts_iterations=70, decimate=True, max_ch_vertex=72)
    files = []
    for number, (points, triangles) in enumerate(parts):
        filename = f"{name}-collision-{number:02}.obj"
        save_obj(output / filename, points, triangles)
        files.append(filename)
    if not files:
        raise RuntimeError(f"No collision meshes for {name}")

    marks = []
    for direction in (1, -1):
        pos = direction * (half_size[0] - .005)
        section = visual[np.abs(visual[:, 0] - pos) <= .004]
        if len(section) < 6:
            raise RuntimeError(f"No surface for {name}'s heading marker")
        top = section[np.argsort(section[:, 2])[-6:]]
        marks.append([float(pos), float(np.median(top[:, 1])), float(np.max(top[:, 2]) + .001)])
    relative = f"Assets/Object/RoboDojo/Rigid/{category}/{index:05}/object.usdz"
    print(f"{name}: {len(faces)} visible triangles, {len(files)} collision meshes", flush=True)
    return {"source": relative, "visual": visual_name, "collision": files, "source_approximation": str(original),
            "half_size_m": half_size.tolist(), "mass_kg": metadata["physics"]["mass"],
            "nose_marker_m": marks[0], "tail_marker_m": marks[1],
            "robodojo_origin_m": (-center).tolist(),
            "robodojo_front_axis": transform.apply(asset_front_axis(metadata)).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="directory with downloaded USDZ and metadata pairs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    coacd.set_log_level("warn")
    manifest = {"dataset": DATASET, "revision": REVISION, "dataset_license": "Apache-2.0", "uniform_scale": 1.0,
                "layout": "Assets/Eval_Layout/RoboDojo/arx_x5/0/pack_objects_into_box_random_0.json",
                "objects": {name: convert(name, args.source, args.output) for name in OBJECTS}}
    manifest_path = args.output / "manifest.json"
    if manifest_path.is_file():
        box = json.loads(manifest_path.read_text(encoding="utf-8")).get("box")
        if box is not None:
            manifest["box"] = box
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
