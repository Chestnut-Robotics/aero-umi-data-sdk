"""Play a recording in 3D with Rerun: both hands with their touch, the same motion on the Aero robot hand, videos and forces.

    python examples/view.py recording.mcap                 # opens the viewer
    python examples/view.py recording.mcap --save out.rrd  # writes a file to open later with: rerun out.rrd
"""
import argparse
import io

import _path  # noqa: F401
import av
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from hand_model import Hand
from matplotlib.colors import LinearSegmentedColormap
from umi_data import FINGERS, PADS, POSE_TOPICS, SIDES, Recording, matrices, nearest, press, vectors

AXES = [[214, 51, 46], [31, 138, 76], [40, 100, 200]]     # x red, y green, z blue
COLORS = {"thumb": [230, 90, 40], "index": [40, 110, 200], "middle": [40, 150, 90], "ring": [160, 80, 190], "pinky": [200, 160, 20]}
VIDEOS = {"head_camera_left_optical": "Head, left", "head_camera_right_optical": "Head, right",
          "left_wrist_camera_optical": "Left wrist", "right_wrist_camera_optical": "Right wrist"}
SHELL, BONE, ROBOT = [198, 204, 214], [226, 164, 104], [120, 150, 190]
PRESS = LinearSegmentedColormap.from_list("press", ["#5d6a80", "#f2a100", "#e02020"])
FULL = 150                 # reading drawn in the brightest colour
ARROW = 0.0002             # metres of arrow per unit of force
LIFT = 0.0023              # metres; the taxels lie under the pad's cover, so they are drawn this far out of it to be seen
MIN_PRESS = 5              # a finger gets an arrow when its force is above this


def log_recording(rec, video=True, hz=60):
    """Send the whole recording to the current Rerun stream."""
    def clock(t):
        return rr.TimeColumn("time", duration=(np.asarray(t) - rec.start) / 1e9)

    def log_poses(entity, t, T):
        rr.send_columns(entity, indexes=[clock(t)], columns=rr.Transform3D.columns(translation=T[:, :3, 3], mat3x3=T[:, :3, :3]))

    def log_hand(entity, hand, poses, color):
        for link, (vertices, faces) in hand.meshes.items():
            rr.log(f"{entity}/{link}", rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces, vertex_normals=normals(vertices, faces),
                                                 albedo_factor=color), static=True)
            log_poses(f"{entity}/{link}", grid, poses[link])

    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("robot", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    grid = rec.ticks(hz)
    for frame in POSE_TOPICS:
        t, T = rec.pose(frame)
        T = T[nearest(t, grid)]
        log_poses(f"world/{frame}", grid, T)
        rr.log(f"world/path/{frame}", rr.LineStrips3D([T[:, :3, 3]], radii=0.0004, colors=[200, 204, 210]), static=True)
    for camera in rec.cameras.values():
        M = camera.T_parent__camera
        rr.log(f"world/{camera.parent}/{camera.frame}", rr.Transform3D(translation=M[:3, 3], mat3x3=M[:3, :3]), static=True)
        rr.log(f"world/{camera.parent}/{camera.frame}/axes", rr.Arrows3D(vectors=np.eye(3) * 0.015, colors=AXES, radii=0.0007), static=True)

    for side in SIDES:
        base = f"world/{side}_hand_base_link"
        hand, robot = Hand(side), Hand(side, "aero_hand")
        t, names, q = rec.joints(side)
        q = q[nearest(t, grid)]
        poses = hand.poses(names, q)
        log_hand(f"{base}/hand", hand, poses, SHELL)
        # the robot hand has the same joints and nearly the same size, so it stands where the wearer's hand was
        t, T = rec.pose(f"{side}_hand_base_link")
        log_poses(f"robot/{side}_hand_base_link", grid, T[nearest(t, grid)])
        log_hand(f"robot/{side}_hand_base_link/hand", robot, robot.poses(names, robot.limit(names, q)), ROBOT)
        for finger, line in hand.bones(poses).items():
            rr.send_columns(f"{base}/bones/{finger}", indexes=[clock(grid)], columns=rr.LineStrips3D.columns(strips=line))
            rr.log(f"{base}/bones/{finger}", rr.LineStrips3D.from_fields(radii=0.0028, colors=BONE), static=True)
        for pad in PADS:
            t, a = rec.tactile(side, pad)
            if not len(t):
                continue
            colors = (PRESS(np.clip(press(a) / FULL, 0, 1)) * 255).astype(np.uint8)
            points = matrices(a)[..., :3, :] @ [0, 0, LIFT, 1]
            rr.send_columns(f"{base}/touch/{pad}", indexes=[clock(t)], columns=[
                *rr.Points3D.columns(positions=points.reshape(-1, 3), colors=colors.reshape(-1, 4)).partition([points.shape[1]] * len(t))])
            rr.log(f"{base}/touch/{pad}", rr.Points3D.from_fields(radii=0.0013 if pad == "palm" else 0.0009), static=True)
        for finger in FINGERS:
            t, a = rec.force(side, finger)
            if len(t):
                rr.log(f"force/{side}/{finger}", rr.SeriesLines(names=finger, colors=COLORS[finger]), static=True)
                rr.send_columns(f"force/{side}/{finger}", indexes=[clock(t)], columns=rr.Scalars.columns(scalars=a["fz"].astype(float)))
                on = a["fz"] > MIN_PRESS                                     # the resultant, drawn as an arrow that ends on the pad
                v, tip = vectors(a) * ARROW, matrices(a)[:, :3, :] @ [0, 0, LIFT, 1]
                rr.send_columns(f"{base}/force/{finger}", indexes=[clock(t)], columns=[
                    *rr.Arrows3D.columns(origins=(tip - v)[on], vectors=v[on]).partition(on.astype(int))])
                rr.log(f"{base}/force/{finger}", rr.Arrows3D.from_fields(radii=0.0012, colors=COLORS[finger]), static=True)

    for camera in VIDEOS if video else ():
        # the right wrist camera is mounted upside down: turned for display only, the calibration is for the stored image
        t, data = encode(rec, camera, turned=camera == "right_wrist_camera_optical")
        asset = rr.AssetVideo(contents=data, media_type="video/mp4")
        rr.log(f"video/{camera}", asset, static=True)
        rr.send_columns(f"video/{camera}", indexes=[clock(t)], columns=rr.VideoFrameReference.columns_nanos(asset.read_frame_timestamps_nanos()))


def blueprint(rec, video=True):
    """The window: videos on the left, both hands in 3D and on the robot, the palm side of each hand with its touch, and the forces."""
    t, head = rec.pose("head_tracker")
    hands = np.concatenate([rec.pose(f"{s}_hand_base_link")[1][:, :3, 3] for s in SIDES])
    target = np.median(hands, 0)
    back = np.median(head[:, :3, 3], 0) - target
    back[2] = 0
    eye = target + back / np.linalg.norm(back) * 0.24 + [0, 0, 0.3]                      # over the wearer's shoulder
    plain = dict(background=[246, 247, 249], line_grid=rrb.LineGrid3D(visible=False))
    above = rrb.EyeControls3D(position=eye, look_target=target, eye_up=[0, 0, 1])
    world = rrb.Spatial3DView(origin="world", name="Recorded: Aero UMI", contents=["$origin/**", "- $origin/head_tracker/**", "- $origin/path/head_tracker"], eye_controls=above, **plain)
    robot = rrb.Spatial3DView(origin="robot", name="Same motion: Aero Hand", eye_controls=above, **plain)
    touch = [rrb.Spatial3DView(origin=f"world/{s}_hand_base_link", name=f"{s.capitalize()} hand, palm side", contents=["$origin/hand/**", "$origin/bones/**", "$origin/touch/**", "$origin/force/**"],
                               eye_controls=rrb.EyeControls3D(position=[0, -0.17, -0.08], look_target=[0, -0.03, 0.065], eye_up=[0, 0, 1]), **plain) for s in SIDES]
    forces = [rrb.TimeSeriesView(origin=f"force/{s}", name=f"{s.capitalize()} hand, fz", plot_legend=rrb.PlotLegend(visible=False)) for s in SIDES]
    right = rrb.Vertical(rrb.Horizontal(world, robot), rrb.Horizontal(*touch), rrb.Horizontal(*forces), row_shares=[3, 3, 1.2])
    videos = rrb.Grid(*[rrb.Spatial2DView(origin=f"video/{c}", name=n) for c, n in VIDEOS.items()], grid_columns=1)
    return rrb.Blueprint(rrb.Horizontal(videos, right, column_shares=[1, 2.4]) if video else right, collapse_panels=True)


def encode(rec, camera, turned=False, size=(640, 360)):
    """One camera as a small H.264 video, which every viewer and browser can play. Returns the frame times and the file."""
    out, times = io.BytesIO(), []
    with av.open(out, "w", format="mp4") as f:
        stream = f.add_stream("libx264", rate=30, options={"crf": "25", "preset": "veryfast", "g": "30", "bf": "0"})
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        for t, image in rec.frames(camera, size=size):
            times.append(t)
            f.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(image[::-1, ::-1] if turned else image), format="rgb24")))
        f.mux(stream.encode())
    return np.array(times), out.getvalue()


def normals(vertices, faces):
    """Smooth vertex normals."""
    a, b, c = (vertices[faces[:, i]] for i in range(3))
    n = np.zeros_like(vertices)
    for i in range(3):
        np.add.at(n, faces[:, i], np.cross(b - a, c - a))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--save", help="write an .rrd file instead of opening the viewer")
    ap.add_argument("--no-video", action="store_true", help="skip the four cameras")
    args = ap.parse_args()

    rec = Recording(args.recording)
    rr.init("aero_umi_data", spawn=not args.save)
    if args.save:
        rr.save(args.save)
    rr.send_blueprint(blueprint(rec, not args.no_video))
    log_recording(rec, not args.no_video)
    if args.save:
        print(args.save)
