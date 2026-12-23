"""The Aero UMI hand, and the Aero robot hand, as 3D models that follow the recorded joint angles.

    hand = Hand("right")
    t, names, q = rec.joints("right")
    poses = hand.poses(names, q)                       # {link: (N, 4, 4)} in right_hand_base_link
    vertices, faces = hand.meshes["right_index_distal_link"]

The robot hand has the same 15 joints, so recorded angles drive it as they are, within its joint limits:

    robot = Hand("right", "aero_hand")
    poses = robot.poses(names, robot.limit(names, q))

The models are assets/{umi,aero_hand}/{side}/hand.urdf. Any URDF tool can read them: the joints have the names used in the recordings.

Both hands carry the same tactile pads. The taxels are kept apart from the URDFs, in assets/taxels.json, and load on request:

    hand = Hand("right", taxels=True)
    taxels = hand.taxel_poses(hand.poses(names, q))    # {pad: (N, taxels, 4, 4)} in right_hand_base_link
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ASSETS = Path(__file__).parent / "assets"
# The last joint of index, middle and ring follows the one before it. The URDF holds the best straight line; this is the curve (rad).
IP = [0, 0.192, 0.384, 0.576, 0.768, 0.96, 1.152, 1.344, 1.536, 1.729]
DIP = [0, 0.1512, 0.3144, 0.4778, 0.6343, 0.7807, 0.9158, 1.0396, 1.1528, 1.2558]


class Hand:
    def __init__(self, side, model="umi", taxels=False):
        folder = ASSETS / model / side
        root = ET.parse(folder / "hand.urdf").getroot()
        self.side, self.base = side, f"{side}_hand_base_link"
        self.joints = [_joint(j) for j in root.findall("joint")]            # parents come before children
        self.limits = {j.get("name"): tuple(float(j.find("limit").get(k)) for k in ("lower", "upper")) for j in root.findall("joint") if j.find("limit") is not None}
        self.meshes = {}
        for link in root.findall("link"):
            mesh = link.find("visual/geometry/mesh")
            if mesh is not None:
                self.meshes[link.get("name")] = _stl(folder / mesh.get("filename"))
        self.taxels = load_taxels(side) if taxels else {}           # {pad: (taxels, 4, 4)} in the pad frame

    def poses(self, names, q):
        """Pose of every link in the hand base, (N, 4, 4) each, for joint angles q (N, 15) in the order of names."""
        q = dict(zip(names, np.atleast_2d(q).T))
        out = {self.base: np.tile(np.eye(4), (len(next(iter(q.values()))), 1, 1))}
        for name, parent, child, origin, axis, follows in self.joints:
            T = out[parent] @ origin
            if axis is not None:
                angle = np.interp(q[follows], IP, DIP) if follows else q[name]
                turn = np.tile(np.eye(4), (len(angle), 1, 1))
                turn[:, :3, :3] = Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
                T = T @ turn
            out[child] = T
        return out

    def taxel_poses(self, poses):
        """Pose of every taxel in the hand base, {pad: (N, taxels, 4, 4)}, from the link poses of poses()."""
        return {pad: poses[f"{self.side}_{pad}_pad_link"][:, None] @ T for pad, T in self.taxels.items()}

    def limit(self, names, q):
        """Joint angles q (N, 15) kept within the joint limits of this hand."""
        low, high = np.array([self.limits[n] for n in names]).T
        return np.clip(q, low, high)

    def bones(self, poses):
        """Lines from the wrist through the joints of each finger to its pad: {finger: (N, points, 3)} in the hand base."""
        lines = {}
        for finger in ("index", "middle", "ring", "pinky"):
            links = [child for _, _, child, *_ in self.joints if child.startswith(f"{self.side}_{finger}_") and "proximal" not in child]
            lines[finger] = np.stack([poses[link][:, :3, 3] for link in (self.base, *links)], 1)
        return lines


def load_taxels(side):
    """The taxels of one hand from assets/taxels.json: {pad: (taxels, 4, 4)}, each taxel's pose in its pad frame."""
    pads = json.loads((ASSETS / "taxels.json").read_text())[side]["pads"]
    out = {}
    for pad, p in pads.items():
        T = np.tile(np.eye(4), (len(p["position"]), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(p["orientation"]).as_matrix()
        T[:, :3, 3] = p["position"]
        out[pad] = T
    return out


def _joint(j):
    origin, axis, mimic = j.find("origin"), j.find("axis"), j.find("mimic")
    T = np.eye(4)
    T[:3, 3] = [float(x) for x in origin.get("xyz").split()]
    T[:3, :3] = Rotation.from_euler("xyz", [float(x) for x in origin.get("rpy").split()]).as_matrix()
    return (j.get("name"), j.find("parent").get("link"), j.find("child").get("link"), T,
            None if axis is None else np.array([float(x) for x in axis.get("xyz").split()]), None if mimic is None else mimic.get("joint"))


def _stl(path):
    """Binary STL -> vertices (V, 3) and faces (F, 3)."""
    data = path.read_bytes()
    corners = np.frombuffer(data, np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("_", "<u2")]), offset=84)["v"].reshape(-1, 3)
    vertices, faces = np.unique(corners, axis=0, return_inverse=True)
    return vertices, faces.reshape(-1, 3)
