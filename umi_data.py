"""Read an Aero UMI recording (format 1.1, see docs/FORMAT.md).

    rec = Recording("recording.mcap")
    t, T_world__hand = rec.pose("right_hand_base_link")       # (N,), (N, 4, 4)
    t, taxels = rec.tactile("right", "index")                 # (N,), (N, 54) with named fields
    force = vectors(taxels)                                   # (N, 54, 3) in the hand base

Times are int64 nanoseconds on one clock. T_A__B is the pose of frame B in frame A: p_A = T_A__B @ p_B.
"""
import json
import warnings
from dataclasses import dataclass

import av
import numpy as np
import yaml
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

__version__ = "1.1.0"                                       # the first two numbers are the newest format it reads
FORMATS = ("1.1",)                                          # recording formats it reads, oldest first
SIDES = ("left", "right")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
PADS = (*FINGERS, "palm")
POSE_TOPICS = {"head_tracker": "/head/tracker/pose", "left_hand_base_link": "/hand/left/base_link/pose",
               "right_hand_base_link": "/hand/right/base_link/pose"}
NUMPY = {1: "u1", 3: "<u2", 7: "<f4"}                       # foxglove.PackedElementField.NumericType


@dataclass
class Camera:
    frame: str                                             # for example right_wrist_camera_optical
    topic: str
    parent: str                                            # the tracked frame the camera is fixed to
    T_parent__camera: np.ndarray                           # 4x4
    K: np.ndarray                                          # 3x3
    D: np.ndarray                                          # 4 coefficients, OpenCV fisheye model
    width: int
    height: int

    def project(self, p_camera):
        """(N, 3) points in the camera frame -> (N, 2) pixels. Points behind the camera give NaN."""
        p = np.asarray(p_camera, float).reshape(-1, 3)
        x, y, z = np.where(p[:, 2:] > 0, p, np.nan).T
        r = np.hypot(x, y)
        a = np.arctan2(r, z)
        k1, k2, k3, k4 = self.D
        bent = a * (1 + k1 * a**2 + k2 * a**4 + k3 * a**6 + k4 * a**8)      # Kannala-Brandt, as in cv2.fisheye
        scale = np.divide(bent, r, out=1 / z, where=r > 1e-9)
        return np.stack([self.K[0, 0] * x * scale + self.K[0, 2], self.K[1, 1] * y * scale + self.K[1, 2]], 1)


class Recording:
    def __init__(self, path):
        self.path = str(path)
        with open(path, "rb") as f:
            reader = make_reader(f)
            summary = reader.get_summary()
            files = {a.name: a.data for a in reader.iter_attachments()}
            metadata = {m.name: m.metadata for m in reader.iter_metadata()}
        self.format_version = metadata.get("dataset", {}).get("format_version", "unknown")      # for example "1.1"
        _check_format(self.path, self.format_version)
        stats = summary.statistics
        self.start, self.end = stats.message_start_time, stats.message_end_time
        self.topics = {c.topic: stats.channel_message_counts.get(i, 0) for i, c in sorted(summary.channels.items(), key=lambda x: x[1].topic)}
        self.scene = json.loads(files["scene.json"])
        labels = [name for name in files if name.endswith(".actions.json")]
        self.labels = json.loads(files[labels[0]]) if labels else None  # subtasks and actions, see actions()
        self.layout = json.loads(files["tactile_layout.json"])
        calibration = yaml.safe_load(files["calibration.yaml"])
        fixed = {t["child_frame"]: t for t in calibration["transforms"]}
        self.cameras = {name: Camera(name, c["topic"], fixed[name]["parent_frame"], np.array(fixed[name]["matrix"], float),
                                     np.array(c["K"], float), np.array(c["D"], float), c["width"], c["height"])
                        for name, c in calibration["cameras"].items()}

    @property
    def duration(self):
        """Seconds."""
        return (self.end - self.start) / 1e9

    def actions(self):
        """The labelled actions, in order: a list of dicts with subtask, subtask_result, action, action_expectation,
        action_score, start_s and end_s (seconds from the start), and t_start and t_end (nanoseconds on the
        recording clock, like every other time here). Empty if the recording has no labels."""
        out = []
        for subtask in (self.labels or {}).get("subtasks", []):
            for a in subtask["actions"]:
                out.append({"subtask": subtask["subtask"], "subtask_result": subtask.get("subtask_result"),
                            "action": a["action"], "action_expectation": a.get("action_expectation"),
                            "action_score": a.get("action_score"), "start_s": a["start_s"], "end_s": a["end_s"],
                            "t_start": self.start + round(a["start_s"] * 1e9), "t_end": self.start + round(a["end_s"] * 1e9)})
        return out

    def ticks(self, hz):
        """Evenly spaced times over the recording, for putting streams on one clock with nearest()."""
        return self.start + np.round(np.arange(int(np.ceil(self.duration * hz))) * 1e9 / hz).astype(np.int64)

    def messages(self, topic):
        """Yield (time, decoded message) of one topic."""
        with open(self.path, "rb") as f:
            for _, _, m, d in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=[topic]):
                yield m.log_time, d

    def pose(self, frame):
        """Times and world poses (N, 4, 4) of head_tracker, left_hand_base_link or right_hand_base_link."""
        t, v = [], []
        for time, d in self.messages(POSE_TOPICS[frame]):
            p, q = d.pose.position, d.pose.orientation
            t.append(time)
            v.append((p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        return np.array(t, np.int64), matrices(np.array(v, float).reshape(-1, 7))

    def joints(self, side):
        """Times, joint names and finger joint angles (N, 15) in radians."""
        t, q, names = [], [], []
        for time, d in self.messages(f"/hand/{side}/joint_states"):
            names = names or [j.name for j in d.joints]
            t.append(time)
            q.append([j.position for j in d.joints])
        return np.array(t, np.int64), names, np.array(q)

    def tactile(self, side, pad):
        """Times and taxels (N, taxels): fields x y z qx qy qz qw, fx fy fz (palm: pressure), index, row, col."""
        return self._cloud(f"/hand/{side}/tactile/{pad}/points")

    def force(self, side, finger):
        """Times and resultant force (N,): fields x y z qx qy qz qw fx fy fz."""
        t, v = self._cloud(f"/hand/{side}/force/{finger}/point")
        return t, v[:, 0] if len(t) else v

    def _cloud(self, topic):
        t, v = [], []
        for time, d in self.messages(topic):
            t.append(time)
            v.append(np.frombuffer(d.data, [(f.name, NUMPY[f.type]) for f in d.fields]))
        return np.array(t, np.int64), np.array(v)

    def frames(self, camera, size=None):
        """Yield (time, RGB image) of one camera, in order. size = (width, height) scales the images."""
        decoder = av.CodecContext.create("hevc", "r")
        decoder.thread_type = "AUTO"
        times = []

        def images(packet):
            for frame in decoder.decode(packet):
                yield times[frame.pts], frame.to_ndarray(format="rgb24", **dict(zip(("width", "height"), size or ())))

        for time, d in self.messages(self.cameras[camera].topic):
            packet = av.Packet(d.data)
            packet.pts = len(times)
            times.append(time)
            yield from images(packet)
        yield from images(None)


def _check_format(path, version):
    """Stop at a format this reader does not know; warn at a newer one that it can still read."""
    try:
        major, minor = map(int, version.split("."))
    except ValueError:
        major, minor = 0, 0
    (oldest_major, oldest_minor), (_, newest_minor) = (tuple(map(int, v.split("."))) for v in (FORMATS[0], FORMATS[-1]))
    if major != oldest_major or minor < oldest_minor:
        raise ValueError(f"{path}: format {version}, but umi_data {__version__} reads format {' and '.join(FORMATS)}")
    if minor > newest_minor:
        warnings.warn(f"{path}: format {version} is newer than umi_data {__version__}. Update the SDK to read all of it.", stacklevel=3)


def matrices(a):
    """(..., 7) x y z qx qy qz qw, or an array with those fields -> (..., 4, 4) transforms."""
    if a.dtype.names:
        a = np.stack([a[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], -1).astype(float)
    T = np.zeros((*a.shape[:-1], 4, 4))
    T[..., :3, :3] = Rotation.from_quat(a[..., 3:].reshape(-1, 4)).as_matrix().reshape(*a.shape[:-1], 3, 3)
    T[..., :3, 3] = a[..., :3]
    T[..., 3, 3] = 1
    return T


def vectors(a):
    """Readings of tactile() or force() as (..., 3) vectors in the hand base. A press acts along -z of the taxel."""
    if "pressure" in a.dtype.names:
        local = np.stack([np.zeros_like(a["pressure"]), np.zeros_like(a["pressure"]), -a["pressure"]], -1)
    else:
        local = np.stack([a["fx"], a["fy"], -a["fz"]], -1)
    return np.einsum("...ij,...j->...i", matrices(a)[..., :3, :3], local.astype(float))


def press(a):
    """How hard each taxel is pressed: fz on the fingers, pressure on the palm."""
    return a["pressure" if "pressure" in a.dtype.names else "fz"]


def transform(T, p):
    """Apply a 4x4 transform to (..., 3) points."""
    return np.asarray(p) @ T[:3, :3].T + T[:3, 3]


def nearest(times, t):
    """Index of the sample closest in time to each t."""
    i = np.clip(np.searchsorted(times, t), 1, len(times) - 1) if len(times) > 1 else np.zeros_like(t)
    return np.where(np.abs(t - times[i - 1]) <= np.abs(times[i] - t), i - 1, i) if len(times) > 1 else i
