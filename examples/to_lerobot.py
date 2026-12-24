"""Turn recordings into one LeRobot dataset, an episode per recording.

    pip install "lerobot[dataset]"
    python examples/to_lerobot.py *.mcap -o lerobot_data --repo-id my/aero_umi

Every row is one tick of a clock at --fps; each stream gives the sample nearest in time.
  observation.state                      (44,)  for left, then right: hand base in the world x y z qx qy qz qw, 15 joint angles (rad)
  action                                 (44,)  the state one tick later
  observation.head_pose                  (7,)   head tracker in the world x y z qx qy qz qw
  observation.force.{side}               (15,)  resultant fx fy fz of each finger, in the hand base
  observation.tactile.{side}.{finger}    (taxels, 3)  fx fy fz in each taxel's own frame
  observation.tactile.{side}.palm        (taxels, 1)  pressure
  observation.images.{head_left, head_right, wrist_left, wrist_right}     video, as captured
The task is the description of the recording. Quaternions keep their sign from one row to the next.
aero_umi_versions.json, in the dataset folder, has the format version of every recording and the version of umi_data.py.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from scipy.spatial.transform import Rotation
from umi_data import FINGERS, PADS, SIDES, Recording, __version__, nearest, vectors

CAMERAS = {"head_left": "head_camera_left_optical", "head_right": "head_camera_right_optical",
           "wrist_left": "left_wrist_camera_optical", "wrist_right": "right_wrist_camera_optical"}
TAXELS = dict(thumb=57, index=54, middle=54, ring=54, pinky=54, palm=213)
POSE = ("x", "y", "z", "qx", "qy", "qz", "qw")


def pose(T):
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
    return np.hstack([T[:, :3, 3], q])


def numbers(rec, t):
    """{feature: (values, names)} of everything but the pictures. A pad that a recording lacks is filled with NaN."""
    out, state, names = {}, [], []
    for side in SIDES:
        times, T = rec.pose(f"{side}_hand_base_link")
        state.append(pose(T[nearest(times, t)]))
        times, joints, q = rec.joints(side)
        state.append(q[nearest(times, t)])
        names += [f"{side}_{n}" for n in (*POSE, *joints)]
    out["observation.state"] = np.hstack(state), names
    out["action"] = np.vstack([out["observation.state"][0][1:], out["observation.state"][0][-1:]]), names
    times, T = rec.pose("head_tracker")
    out["observation.head_pose"] = pose(T[nearest(times, t)]), list(POSE)
    for side in SIDES:
        force = np.full((len(t), 5, 3), np.nan)
        for i, finger in enumerate(FINGERS):
            times, a = rec.force(side, finger)
            if len(times):
                force[:, i] = vectors(a[nearest(times, t)])
        out[f"observation.force.{side}"] = force.reshape(-1, 15), [f"{f}_{k}" for f in FINGERS for k in ("fx", "fy", "fz")]
        for pad in PADS:
            keys = ("pressure",) if pad == "palm" else ("fx", "fy", "fz")
            times, a = rec.tactile(side, pad)
            a = a[nearest(times, t)] if len(times) else None
            v = np.full((len(t), TAXELS[pad], len(keys)), np.nan) if a is None else np.stack([a[k] for k in keys], -1)
            out[f"observation.tactile.{side}.{pad}"] = v, ["taxel", "reading"]
    return {k: (v.astype(np.float32), n) for k, (v, n) in out.items()}


def pictures(rec, camera, t, size):
    """The frame nearest to each tick, one after the other."""
    frames = rec.frames(camera, size=size)
    now = after = next(frames)
    for tick in t:
        while after is not None and after[0] <= tick:
            now, after = after, next(frames, None)
        yield now[1] if after is None or tick - now[0] <= after[0] - tick else after[1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("-o", "--out", default="lerobot_data", help="new folder for the dataset")
    ap.add_argument("--repo-id", default="local/aero_umi")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=(640, 360), metavar=("WIDTH", "HEIGHT"))
    args = ap.parse_args()

    dataset, versions = None, {}
    for path in args.recordings:
        rec = Recording(path)
        versions[Path(path).name] = rec.format_version
        t = rec.ticks(args.fps)
        values = numbers(rec, t)
        if dataset is None:
            features = {k: dict(dtype="float32", shape=v.shape[1:], names=n) for k, (v, n) in values.items()}
            features |= {f"observation.images.{c}": dict(dtype="video", shape=(args.size[1], args.size[0], 3), names=["height", "width", "channels"]) for c in CAMERAS}
            dataset = LeRobotDataset.create(args.repo_id, args.fps, features, root=args.out, robot_type="aero_umi", image_writer_threads=8)
        views = zip(*(pictures(rec, camera, t, tuple(args.size)) for camera in CAMERAS.values()))
        for i, images in enumerate(views):
            dataset.add_frame({**{k: v[i] for k, (v, _) in values.items()}, **{f"observation.images.{c}": x for c, x in zip(CAMERAS, images)},
                               "task": rec.scene["description"]})
        dataset.save_episode()
        print(f"{Path(path).name}: {len(t)} rows")
    dataset.finalize()
    (Path(args.out) / "aero_umi_versions.json").write_text(json.dumps({"sdk_version": __version__, "format_version": versions}, indent=2) + "\n")
    print(args.out)
