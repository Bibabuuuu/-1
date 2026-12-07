"""Install painted scanned meshes and their collision parts into Panda MJCF."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from panda_cup_tray_scene import add_geom, vec

ASSET_ROOT = Path(__file__).with_name("pack-assets") / "robodojo-full-size"


@dataclass(frozen=True)
class PackingMesh:
    visual: Path
    collision: tuple[Path, ...]
    half_size: tuple[float, float, float]
    mass: float
    nose: tuple[float, float, float]
    tail: tuple[float, float, float]
    robodojo_origin: tuple[float, float, float] = (0., 0., 0.)
    robodojo_front: tuple[float, float, float] = (1., 0., 0.)


@lru_cache(maxsize=1)
def packing_manifest():
    return json.loads((ASSET_ROOT / "manifest.json").read_text(encoding="utf-8"))


def load_meshes():
    manifest = packing_manifest()
    if manifest["uniform_scale"] != 1.0:
        raise ValueError("Packing mesh assets must preserve their original size")
    return {name: PackingMesh(ASSET_ROOT / row["visual"], tuple(ASSET_ROOT / file for file in row["collision"]),
                              tuple(row["half_size_m"]), row["mass_kg"], tuple(row["nose_marker_m"]),
                              tuple(row["tail_marker_m"]), tuple(row.get("robodojo_origin_m", (0., 0., 0.))),
                              tuple(row.get("robodojo_front_axis", (1., 0., 0.))))
            for name, row in manifest["objects"].items()}


def convex_inertia(files, mass):
    # Integrate the tetrahedra from each convex part to its interior point.
    volume = 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for path in files:
        vertices, faces = [], []
        with path.open(encoding="ascii") as stream:
            for line in stream:
                tag, _, values = line.partition(" ")
                if tag == "v":
                    vertices.append([float(v) for v in values.split()])
                elif tag == "f":
                    faces.append([int(v) - 1 for v in values.split()])
        points = np.asarray(vertices)
        surface = points[faces]
        interior = points.mean(axis=0)
        weight = np.abs(np.linalg.det(surface - interior)) / 6
        total = surface.sum(axis=1) + interior
        tetra = np.concatenate((surface, np.broadcast_to(interior, (len(surface), 1, 3))), axis=1)
        volume += weight.sum()
        first += np.einsum("i,ij->j", weight, total) / 4
        second += (np.einsum("i,ij,ik->jk", weight, total, total)
                   + np.einsum("i,ilj,ilk->jk", weight, tetra, tetra)) / 20
    center = first / volume
    covariance = second / volume - np.outer(center, center)
    inertia = mass * (np.trace(covariance) * np.eye(3) - covariance)
    return center, [*np.diag(inertia), inertia[0, 1], inertia[0, 2], inertia[1, 2]]


def add_packing_mesh(asset, body, name, color, mesh, friction):
    center, inertia = convex_inertia(mesh.collision, mesh.mass)
    ET.SubElement(body, "inertial", pos=vec(center), mass=str(mesh.mass), fullinertia=vec(inertia))
    visible = name + "_scanned_surface"
    ET.SubElement(asset, "mesh", name=visible, file=mesh.visual.resolve().as_posix())
    add_geom(body, visible, "mesh", color, mesh=visible, contype=0, conaffinity=0, mass=0)
    for index, path in enumerate(mesh.collision):
        collider = f"{name}_mesh_contact_{index:02}"
        ET.SubElement(asset, "mesh", name=collider, file=path.resolve().as_posix())
        shape = add_geom(body, collider, "mesh", (0, 0, 0, 0), mesh=collider, friction=friction, mass=0,
                         priority=1, solref=(.006, 1), solimp=(.97, .995, .001))
        shape.set("group", "3")
    for tag, marker, ink in (("nose", mesh.nose, (.90, .64, .02, 1)), ("tail", mesh.tail, (.02, .96, .85, 1))):
        add_geom(body, f"{name}_{tag}_mesh_marker", "sphere", ink, pos=marker, size=(.0031,),
                 contype=0, conaffinity=0, mass=0)
