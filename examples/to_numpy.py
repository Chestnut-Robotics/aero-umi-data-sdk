"""Put every stream on one clock and save it as .npz, ready for training code.

    python examples/to_numpy.py recording.mcap [--hz 30] [-o recording.npz]

Each output row holds, for every stream, the sample nearest in time. Streams that a recording lacks are left out.
  format_version, sdk_version              of the recording, and of umi_data.py
  t                          (T,)          seconds from the start
  head_tracker, {side}_hand_base_link, {camera}   (T, 4, 4)  poses in the world
  {side}_joints              (T, 15)       radians; names in joint_names
  {side}_{finger}_force      (T, 3)        resultant in the hand base
  {side}_{pad}_taxels        (T, taxels, 3 or 1)  fx fy fz, or pressure for the palm, in each taxel's own frame
  {side}_{pad}_taxel_poses   (T, taxels, 7)       x y z qx qy qz qw in the hand base
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import numpy as np
from umi_data import FINGERS, PADS, POSE_TOPICS, SIDES, Recording, __version__, nearest, vectors

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("recording")
ap.add_argument("--hz", type=float, default=30)
ap.add_argument("-o", "--out")
args = ap.parse_args()

rec = Recording(args.recording)
t = rec.ticks(args.hz)
out = {"format_version": rec.format_version, "sdk_version": __version__, "t": (t - rec.start) / 1e9}

for frame in POSE_TOPICS:
    times, T = rec.pose(frame)
    out[frame] = T[nearest(times, t)]
for name, camera in rec.cameras.items():
    out[name] = out[camera.parent] @ camera.T_parent__camera
for side in SIDES:
    times, out["joint_names"], q = rec.joints(side)
    out[f"{side}_joints"] = q[nearest(times, t)]
    for finger in FINGERS:
        times, a = rec.force(side, finger)
        if len(times):
            out[f"{side}_{finger}_force"] = vectors(a[nearest(times, t)]).astype(np.float32)
    for pad in PADS:
        times, a = rec.tactile(side, pad)
        if len(times):
            a = a[nearest(times, t)]
            reading = ("pressure",) if pad == "palm" else ("fx", "fy", "fz")
            out[f"{side}_{pad}_taxels"] = np.stack([a[k] for k in reading], -1)
            out[f"{side}_{pad}_taxel_poses"] = np.stack([a[k] for k in ("x", "y", "z", "qx", "qy", "qz", "qw")], -1)

path = args.out or Path(args.recording).with_suffix(".npz").name
np.savez_compressed(path, **out)
for k, v in out.items():
    print(f"{k:34s} {np.shape(v)}")
print(path)
