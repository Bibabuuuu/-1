"""Read the same X5 frames and collision spheres used by the local RoboDojo checkout."""
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from robodojo_landing import x5_base_xy
from robodojo_shoe import X5_ZERO_GAP_M
from robodojo_shoe_vision import TABLE_Z


def xyz(element, key):
    return np.fromstring(element.get(key), sep=" ")


class X5Model:
    def __init__(self, folder):
        import yaml  # Already used by RoboDojo. Only needed for box previews.
        joints = ET.parse(folder / "X5A.urdf").getroot().findall("joint")
        config = yaml.safe_load((folder / "x5.yml").read_bytes())["kinematics"]
        self.links = []
        self.limits = []
        for joint in joints:
            kind = joint.get("type")
            origin = joint.find("origin")
            axis = None if kind == "fixed" else xyz(joint.find("axis"), "xyz")
            if kind == "revolute":
                limit = joint.find("limit")
                self.limits.append((float(limit.get("lower")), float(limit.get("upper"))))
            self.links.append((kind, joint.find("parent").get("link"), joint.find("child").get("link"),
                               xyz(origin, "xyz"), Rotation.from_euler("xyz", xyz(origin, "rpy")), axis))
        if len(self.limits) != 6 or config["base_link"] != "base_link":
            raise ValueError("需要 ARX X5 六关节模型")
        balls = config["collision_spheres"]
        self.points = {k: np.array([b["center"] for b in group]) for k, group in balls.items()}
        self.names = np.array([k for k, group in balls.items() for _ in group])
        self.radii = np.array([b["radius"] for group in balls.values() for b in group])
        self.pads = np.isin(self.names, ("link7", "link8"))
        ignore = config["self_collision_ignore"]
        self.pairs = np.array([(i, j) for i, a in enumerate(self.names)
                               for j, b in enumerate(self.names) if j > i and a != b
                               and b not in ignore.get(a, ()) and a not in ignore.get(b, ())]).T
        self.buffer = np.array([config["self_collision_buffer"].get(k, 0.) for k in self.names])

    def frames(self, arm, joints, opening):
        """Batched FK. Joint angles are rad, measured pad gap and points are m."""
        q = np.atleast_2d(joints)
        if q.shape[1:] != (6,) or not np.isfinite(q).all():
            raise ValueError("关节读数无效")
        lo, hi = np.asarray(self.limits).T
        if np.any((q < lo) | (q > hi)):
            raise ValueError("关节角超过 X5 范围")
        width = np.broadcast_to(opening, (len(q),))
        origins = {"base_link": np.tile(np.r_[x5_base_xy(arm), TABLE_Z], (len(q), 1))}
        rotations = {"base_link": Rotation.from_euler("z", np.full((len(q), 1), np.pi / 2))}
        motor = 0
        for kind, parent, name, offset, frame, axis in self.links:
            pos = origins[parent] + rotations[parent].apply(offset)
            rot = rotations[parent] * frame
            if kind == "revolute":
                rot = rot * Rotation.from_rotvec(q[:, motor, None] * axis)
                motor += 1
            if kind == "prismatic":
                pos += rot.apply(axis) * np.clip((width[:, None] - X5_ZERO_GAP_M) / 2, 0, .044)
            origins[name], rotations[name] = pos, rot
        centers = np.concatenate([origins[k][:, None] + offset @ rotations[k].as_matrix().transpose(0, 2, 1)
                                  for k, offset in self.points.items()], axis=1)
        return np.c_[origins["link6"], rotations["link6"].as_quat(scalar_first=True)], centers

    def check_self(self, centers):
        i, j = self.pairs
        radius = self.radii + self.buffer
        for batch in range(0, len(centers), 40):
            points = centers[batch:batch + 40]
            gaps = np.linalg.norm(points[:, i] - points[:, j], axis=2) - radius[i] - radius[j]
            if gaps.min() < 0:
                k, pair = np.unravel_index(gaps.argmin(), gaps.shape)
                raise ValueError(f"第 {batch+k} 个扫掠样本自碰 {self.names[i[pair]]}/{self.names[j[pair]]}")


@lru_cache(maxsize=2)
def load_model(root):
    if root is None:
        raise ValueError("搬箱预演需要本地 RoboDojo 的 X5A.urdf 与 x5.yml")
    try:
        return X5Model(Path(root) / "third_party/curobo/robot/x5_v2")
    except (ImportError, OSError, ET.ParseError, KeyError) as exc:
        raise ValueError("无法读取 X5 碰撞模型，请检查 RoboDojo 资源与 PyYAML") from exc
