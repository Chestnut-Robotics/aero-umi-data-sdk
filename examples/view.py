"""Play a recording in 3D with Rerun: the head camera and the Aero Hands moving through space as the wearer's head and
hands did, with the fingers and touch; a still pair of Aero UMI showing the touch and the force of every finger; the cameras and the finger forces.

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
from hand_model import Hand, load_taxels
from matplotlib.colors import LinearSegmentedColormap
from umi_data import FINGERS, PADS, SIDES, Recording, nearest, press

HEAD = "head_camera_left_optical"
VIDEOS = {"head_camera_left_optical": "Head camera", "left_wrist_camera_optical": "Left wrist", "right_wrist_camera_optical": "Right wrist"}
COLORS = {"thumb": [255, 140, 60], "index": [80, 160, 255], "middle": [90, 210, 140], "ring": [200, 120, 255], "pinky": [255, 210, 70]}
BACKGROUND, GRID = [17, 20, 26], [52, 58, 70]
UMI, ROBOT = [214, 219, 228], [150, 158, 174]
IDLE = [70, 80, 98]
STILL_SHELL = [112, 120, 136]   # darker, so that the lit taxels stand out
GLOW = LinearSegmentedColormap.from_list("glow", ["#ffb02e", "#ff5a1f", "#fff2c4"])   # a pressed taxel, from light to hard
FULL = 150                 # reading drawn in the brightest colour
LIFT = 0.0023              # metres; the taxels lie under the pad's cover, so they are drawn this far out of it to be seen
TRAIL = 3.0                # seconds of path behind the moving head and hands
AXES = [[230, 60, 50], [60, 200, 90], [60, 130, 240]]     # x red, y green, z blue
ARROW = 0.00025            # metres of arrow per unit of finger force
MIN_PRESS = 5              # a finger gets an arrow when its force is above this
STAND = {"left": [-0.1, 0, 0], "right": [0.1, 0, 0]}        # where the still pair stands, palms to the viewer
STILL = {"thumb_cmc_abd": 1.31}                             # open fingers, thumb turned so that its pad faces the viewer too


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

    def log_touch(entity, side, pad, t, a, big=1.0, lift=LIFT):
        """The taxels of one pad, fixed in the pad frame: small and dark at rest, large and bright when pressed."""
        T = taxels[side][pad]
        level = np.clip(press(a) / FULL, 0, 1)
        lit = level > 0.03
        colors = np.where(lit[..., None], (GLOW(level) * 255).astype(np.uint8), [*IDLE, 255]).astype(np.uint8)
        rr.log(f"{entity}/taxels", rr.Points3D(positions=T[:, :3, 3] + T[:, :3, 2] * lift), static=True)
        rr.send_columns(f"{entity}/taxels", indexes=[clock(t)], columns=[*rr.Points3D.columns(
            colors=colors.reshape(-1, 4), radii=np.where(lit, (0.0009 + 0.0035 * level) * big, 0.00045 * min(big, 1.4)).reshape(-1)).partition([level.shape[1]] * len(t))])

    def log_forces(entity, force, big=1.0, lift=LIFT):
        """Each finger's resultant in its pad frame, drawn as an arrow that ends on the pad."""
        for finger, (t, a) in force.items():
            if not len(t):
                continue
            on = a["fz"] > MIN_PRESS
            v = np.stack([a["fx"], a["fy"], -a["fz"]], -1).astype(float)[on] * ARROW * big
            rr.send_columns(f"{entity}/{finger}/force", indexes=[clock(t)], columns=[
                *rr.Arrows3D.columns(origins=np.array([0, 0, lift]) - v, vectors=v).partition(on.astype(int))])
            rr.log(f"{entity}/{finger}/force", rr.Arrows3D.from_fields(radii=0.0016 * big, colors=COLORS[finger]), static=True)

    grid = rec.ticks(hz)
    rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("still", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    taxels = {side: load_taxels(side) for side in SIDES}

    # the head: its frame, its path, and the head camera with its picture in 3D
    t, T = rec.pose("head_tracker")
    T = T[nearest(t, grid)]
    log_poses("world/head_tracker", grid, T)
    rr.log("world/head_tracker/axes", rr.Arrows3D(vectors=np.eye(3) * 0.05, colors=AXES, radii=0.0018), static=True)
    log_trail("world/trail/head", grid, T[:, :3, 3], int(TRAIL * hz), clock, color=[150, 230, 160])
    camera = rec.cameras[HEAD]
    M, K = camera.T_parent__camera, camera.K * [[0.5], [0.5], [1]]            # the video is drawn at half size
    rr.log(f"world/head_tracker/{HEAD}", rr.Transform3D(translation=M[:3, 3], mat3x3=M[:3, :3]), static=True)
    rr.log(f"world/head_tracker/{HEAD}", rr.Pinhole(image_from_camera=K, resolution=[640, 360], camera_xyz=rr.ViewCoordinates.RDF,
                                                     image_plane_distance=0.05, color=[150, 230, 160], line_width=0.0008), static=True)
    for side in SIDES:
        umi, robot = Hand(side), Hand(side, "aero_hand")
        t, names, q = rec.joints(side)
        q = q[nearest(t, grid)]
        umi_poses, robot_poses = umi.poses(names, q), robot.poses(names, robot.limit(names, q))
        touch = {pad: rec.tactile(side, pad) for pad in PADS}
        force = {finger: rec.force(side, finger) for finger in FINGERS}

        # the Aero Hand where the wearer's hand was, its fingers following, with the path of its wrist over the last seconds
        base = f"world/{side}_hand_base_link"
        t, T = rec.pose(f"{side}_hand_base_link")
        T = T[nearest(t, grid)]
        log_poses(base, grid, T)
        rr.log(f"{base}/axes", rr.Arrows3D(vectors=np.eye(3) * 0.04, colors=AXES, radii=0.0014), static=True)
        log_hand(f"{base}/hand", robot, robot_poses, ROBOT)
        log_trail(f"world/trail/{side}", grid, T[:, :3, 3], int(TRAIL * hz), clock)
        for pad, (t, a) in touch.items():
            log_poses(f"{base}/pads/{pad}", grid, robot_poses[f"{side}_{pad}_pad_link"])
            if len(t):
                log_touch(f"{base}/pads/{pad}", side, pad, t, a)
        log_forces(f"{base}/pads", force)

        # the Aero UMI standing still with open fingers: only its touch and finger forces change
        stand = f"still/{side}"
        rr.log(stand, rr.Transform3D(translation=STAND[side]), static=True)
        still = umi.poses(names, [[STILL.get(n, 0) for n in names]])
        for link, (vertices, faces) in umi.meshes.items():
            M = still[link][0]
            rr.log(f"{stand}/hand/{link}", rr.Transform3D(translation=M[:3, 3], mat3x3=M[:3, :3]), static=True)
            rr.log(f"{stand}/hand/{link}", rr.Mesh3D(vertex_positions=vertices, triangle_indices=faces, vertex_normals=normals(vertices, faces),
                                                     albedo_factor=STILL_SHELL), static=True)
        for pad, (t, a) in touch.items():
            M = still[f"{side}_{pad}_pad_link"][0]
            rr.log(f"{stand}/pads/{pad}", rr.Transform3D(translation=M[:3, 3], mat3x3=M[:3, :3]), static=True)
            if len(t):
                log_touch(f"{stand}/pads/{pad}", side, pad, t, a, big=1.8, lift=0.004)
        log_forces(f"{stand}/pads", force, big=1.5, lift=0.004)
        for finger, (t, a) in force.items():
            if len(t):
                rr.log(f"force/{side}/{finger}", rr.SeriesLines(names=finger, colors=COLORS[finger]), static=True)
                rr.send_columns(f"force/{side}/{finger}", indexes=[clock(t)], columns=rr.Scalars.columns(scalars=a["fz"].astype(float)))

    for camera in VIDEOS if video else ():
        # the right wrist camera is mounted upside down: turned for display only, the calibration is for the stored image
        t, data = encode(rec, camera, turned=camera == "right_wrist_camera_optical")
        asset = rr.AssetVideo(contents=data, media_type="video/mp4")
        entity = video_entity(camera)
        rr.log(entity, asset, static=True)
        rr.send_columns(entity, indexes=[clock(t)], columns=rr.VideoFrameReference.columns_nanos(asset.read_frame_timestamps_nanos()))


def video_entity(camera):
    """The head camera's picture sits in its frustum in the 3D scene; the wrist cameras' pictures stand apart."""
    return f"world/head_tracker/{HEAD}/image" if camera == HEAD else f"video/{camera}"


def log_trail(entity, grid, p, n, clock, pieces=6, color=(120, 200, 255)):
    """The last n positions of a moving point, in pieces that fade with age."""
    strips = []
    for i in range(len(grid)):
        past = p[max(0, i - n): i + 1]
        cuts = np.linspace(0, len(past) - 1, pieces + 1).round().astype(int)
        strips += [past[a: max(b, a + 1) + 1] for a, b in zip(cuts[:-1], cuts[1:])]
    rr.send_columns(entity, indexes=[clock(grid)], columns=[*rr.LineStrips3D.columns(strips=strips).partition([pieces] * len(grid))])
    fade = np.linspace(0.1, 1, pieces)
    rr.log(entity, rr.LineStrips3D.from_fields(colors=[[*color, int(255 * f)] for f in fade], radii=[0.0006 + 0.0012 * f for f in fade]),
           static=True)


def blueprint(rec, video=True):
    """The window: cameras and finger forces on the left; the moving Aero Hands and the still Aero UMI in 3D on the right."""
    t, head = rec.pose("head_tracker")
    hands = np.concatenate([rec.pose(f"{s}_hand_base_link")[1][:, :3, 3] for s in SIDES])
    target = np.median(hands, 0)
    back = np.median(head[:, :3, 3], 0) - target
    back[2] = 0
    reach = np.linalg.norm(back)
    back = back / reach
    target = 0.6 * target + 0.4 * np.median(head[:, :3, 3], 0)                              # between the head and the hands, nearer the hands
    eye = target + back * (0.55 + 1.2 * reach) + [0, 0, 0.35 + 0.8 * reach]                  # behind and above the wearer, looking ahead
    dark = dict(background=BACKGROUND, line_grid=rrb.LineGrid3D(visible=True, spacing=0.05, color=GRID, stroke_width=1.0))
    # the world origin is where the tracking set it, not on the floor: the grid goes a little below the lowest hand instead
    floor = rrb.LineGrid3D(visible=True, spacing=0.05, color=GRID, stroke_width=1.0, plane=rr.components.Plane3D.XY.with_distance(float(hands[:, 2].min()) - 0.06))
    world = rrb.Spatial3DView(origin="world", name="Head camera and Aero Hands, moving as recorded", eye_controls=rrb.EyeControls3D(position=eye, look_target=target, eye_up=[0, 0, 1]),
                              background=BACKGROUND, line_grid=floor)
    still = rrb.Spatial3DView(origin="still", name="Aero UMI, touch and finger forces",
                              eye_controls=rrb.EyeControls3D(position=[0, -0.58, 0.14], look_target=[0, 0, 0.085], eye_up=[0, 0, 1]), **dark)
    forces = [rrb.TimeSeriesView(origin=f"force/{s}", name=f"{s.capitalize()} hand, finger force", plot_legend=rrb.PlotLegend(visible=False)) for s in SIDES]
    views = rrb.Horizontal(world, still)
    if not video:
        return rrb.Blueprint(rrb.Vertical(views, rrb.Horizontal(*forces), row_shares=[5, 1]), collapse_panels=True)
    head = rrb.Spatial2DView(origin=f"world/head_tracker/{HEAD}", contents="$origin/image", name="Head camera")
    wrists = rrb.Horizontal(*[rrb.Spatial2DView(origin=f"video/{c}", name=VIDEOS[c]) for c in ("left_wrist_camera_optical", "right_wrist_camera_optical")])
    left = rrb.Vertical(head, wrists, *forces, row_shares=[2.2, 1.3, 1, 1])
    return rrb.Blueprint(rrb.Horizontal(left, views, column_shares=[1, 2.6]), collapse_panels=True)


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
    ap.add_argument("--no-video", action="store_true", help="skip the cameras")
    args = ap.parse_args()

    rec = Recording(args.recording)
    rr.init("aero_umi_data", spawn=not args.save)
    if args.save:
        rr.save(args.save)
    rr.send_blueprint(blueprint(rec, not args.no_video))
    log_recording(rec, not args.no_video)
    if args.save:
        print(args.save)
