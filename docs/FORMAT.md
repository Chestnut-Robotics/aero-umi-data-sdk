# Aero UMI Data Format

Format version 1.1 (2026-12-22)

Each recording is one [MCAP](https://mcap.dev) file. It contains the head and both hands as trajectories in a single gravity-aligned world frame, video from four cameras with full calibration, finger joint angles, and tactile and force readings. Every camera can be placed in the world, and any tracked point can be projected into any image, using only the file itself.

## 1. Conventions

| Item | Convention |
|---|---|
| `world` and trackers | Right-handed, x forward, y left, z up (ROS REP-103) |
| `{side}_hand_base_link` | Right-handed, z along the fingers, y out of the back of the hand, x towards the thumb (right hand) or the little finger (left hand) |
| Taxels and tactile pads | Right-handed, x right, y to the fingertip, z out of the pad (section 7) |
| Camera frames (`*_optical`) | OpenCV: x right, y down, z forward along the optical axis |
| Units | Meters, radians |
| Quaternions | `[x, y, z, w]` |
| Transforms | `T_A__B` is the pose of frame B expressed in frame A, so `p_A = T_A__B · p_B` |
| Matrices | 4×4 homogeneous, row-major |
| Time | Nanoseconds; all streams share one clock |

## 2. World frame

`world` is fixed for the whole recording. **+z points up, opposite to gravity**; x and y span the horizontal plane. All trajectories are expressed in `world`.

## 3. Frame tree

```
world
├── head_tracker                         /head/tracker/pose
│   ├── head_camera_left_optical         T_head_tracker__head_camera_left_optical
│   └── head_camera_right_optical        T_head_tracker__head_camera_right_optical
├── left_hand_base_link                  /hand/left/base_link/pose
│   ├── left_wrist_camera_optical        T_left_hand_base_link__left_wrist_camera_optical
│   └── left_hand_tracker                T_left_hand_base_link__left_hand_tracker
└── right_hand_base_link                 /hand/right/base_link/pose
    ├── right_wrist_camera_optical       T_right_hand_base_link__right_wrist_camera_optical
    └── right_hand_tracker               T_right_hand_base_link__right_hand_tracker
```

- `head_tracker` is the tracking device worn on the head. The two head cameras form a stereo pair.
- `{side}_hand_base_link` is the wrist center, the root of the hand. Finger joints, taxels and forces are relative to it.
- `{side}_hand_tracker` is the tracking device on the back of the hand. It is visible in the head camera images, which makes it a convenient reference point.

Dynamic frames (top level) are published as pose topics. Static frames (indented) are fixed transforms, given both in `/tf_static` and in the calibration file.

## 4. Topics

| Topic | Type | Rate | Content |
|---|---|---|---|
| `/head/tracker/pose` | `foxglove.PoseInFrame` | 200 Hz | Head tracker pose in `world` |
| `/head/camera_left/image` | `foxglove.CompressedVideo` | 30 Hz | H.265, 1280×720, fisheye |
| `/head/camera_right/image` | `foxglove.CompressedVideo` | 30 Hz | H.265, 1280×720, fisheye |
| `/head/camera_{left,right}/camera_info` | `foxglove.CameraCalibration` | – | Intrinsics (constant) |
| `/hand/{side}/base_link/pose` | `foxglove.PoseInFrame` | 200 Hz | Wrist center pose in `world` |
| `/hand/{side}/wrist_camera/image` | `foxglove.CompressedVideo` | ~30 Hz | H.265, 1280×720, fisheye |
| `/hand/{side}/wrist_camera/camera_info` | `foxglove.CameraCalibration` | – | Intrinsics (constant) |
| `/hand/{side}/joint_states` | `foxglove.JointStates` | 500 Hz | 15 finger joint angles (rad) |
| `/hand/{side}/tactile/{finger}/points` | `foxglove.PointCloud` | ~50 Hz | Every taxel of one finger: 6D pose and 3-axis reading |
| `/hand/{side}/tactile/palm/points` | `foxglove.PointCloud` | ~40 Hz | Every taxel of the palm: 6D pose and pressure |
| `/hand/{side}/force/{finger}/point` | `foxglove.PointCloud` | 50–100 Hz | Resultant force of one finger, with the 6D pose of the pad's center |
| `/hand/{side}/tactile/layout` | JSON | – | Fixed taxel layout of every pad (constant) |
| `/tf` | `foxglove.FrameTransforms` | 200 Hz | The three dynamic frames above |
| `/tf_static` | `foxglove.FrameTransforms` | 1 Hz | All static transforms (constant) |

`{side}` is `left` or `right`; `{finger}` is `thumb`, `index`, `middle`, `ring` or `pinky`. Every pose topic shares the same timestamps. The `/tf` and pose topics carry identical data; use whichever suits your tools. In Foxglove, the 3D panel builds the full frame tree from `/tf` and `/tf_static` directly.

## 5. Attachments

These files are stored inside each `.mcap` file as MCAP attachments, so there is nothing extra to download. `umi_data.py` in this repository reads them for you. To save one as a separate file, use the [MCAP command line tool](https://mcap.dev/guides/cli):

```sh
mcap get attachment recording.mcap --name calibration.yaml --output calibration.yaml
```

| Attachment | Content |
|---|---|
| `calibration.yaml` | Camera intrinsics and all static transforms |
| `scene.json` | Task description and key elements of the recording |
| `tactile_layout.json` | The two `tactile/layout` messages, as `{"left": …, "right": …}` |
| `episode_000000.actions.json` | Subtasks and actions with start and end times (section 5.2) |

### 5.1 `calibration.yaml`

```yaml
format_version: '1.1'
cameras:
  head_camera_left_optical:
    topic: /head/camera_left/image
    model: kannala_brandt          # OpenCV cv2.fisheye
    width: 1280
    height: 720
    K: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
    D: [k1, k2, k3, k4]
  # ... one entry per camera
transforms:
  - name: T_left_hand_base_link__left_wrist_camera_optical
    parent_frame: left_hand_base_link
    child_frame: left_wrist_camera_optical
    translation: [x, y, z]          # m
    rotation_xyzw: [x, y, z, w]
    matrix: [[...], [...], [...], [0, 0, 0, 1]]
  # ... one entry per static transform
```

Use images exactly as stored; the intrinsics correspond to the stored image orientation. The right wrist camera is mounted upside down, so its images look inverted. They are stored as captured and match the calibration; rotate them by 180° for display only, as the Foxglove layout does (section 8).

### 5.2 `episode_000000.actions.json`

Labels for the recording: a list of subtasks, each with a list of actions. Times are seconds from the start of the recording. The labels are generated by a model, so `status` is `model_proposal`.

```json
{
  "episode": "episode_000000",
  "clock": "native_recording",
  "status": "model_proposal",
  "subtasks": [
    {
      "subtask_id": "subtask-001",
      "subtask": "Unscrew the black cap from the green bottle",
      "subtask_lead_up": "The situation before the subtask",
      "subtask_expectation": "The intended outcome",
      "subtask_result": "success",
      "start_s": 0.0,
      "end_s": 13.8,
      "actions": [
        {
          "action": "Grasp the bottle and its cap",
          "action_expectation": "The intended outcome",
          "action_score": "optimal",
          "start_s": 0.0,
          "end_s": 2.5
        }
      ]
    }
  ]
}
```

`subtask_result` is `success` or `failure`. `action_score` is `optimal`, `normal`, `suboptimal` or `failure`. `Recording.actions()` in `umi_data.py` returns the actions as a flat list, with their times also on the recording clock.

## 6. Common computations

**Camera pose in `world`**: compose the body trajectory with the static transform.

```
T_world__left_wrist_camera_optical = T_world__left_hand_base_link · T_left_hand_base_link__left_wrist_camera_optical
T_world__head_camera_right_optical = T_world__head_tracker · T_head_tracker__head_camera_right_optical
```

**Hand relative to head**

```
T_head_tracker__left_hand_base_link = inv(T_world__head_tracker) · T_world__left_hand_base_link
```

**Project a world point into an image (Python)**

```python
import numpy as np, cv2

def project(p_world, T_world__cam, K, D):
    T_cam__world = np.linalg.inv(T_world__cam)
    p_cam = T_cam__world[:3, :3] @ p_world + T_cam__world[:3, 3]
    if p_cam[2] <= 0:
        return None                      # behind the camera
    uv, _ = cv2.fisheye.projectPoints(p_cam.reshape(1, 1, 3),
                                      np.zeros(3), np.zeros(3), K, D.reshape(4, 1))
    return uv[0, 0]                      # pixel (u, v)
```

To match a pose to a video frame, use the pose sample nearest to the frame's timestamp.

## 7. Hand data

**Joint names** (same order on both hands): `thumb_cmc_abd`, `thumb_cmc_flex`, `thumb_ip`, `index_cmc_abd`, `index_cmc_flex`, `index_ip`, `middle_cmc_abd`, `middle_cmc_flex`, `middle_ip`, `ring_cmc_abd`, `ring_cmc_flex`, `ring_ip`, `pinky_cmc_abd`, `pinky_cmc_flex`, `pinky_ip`.

### 7.1 Tactile

**At every instant, every taxel has a 6D pose in the hand base and a reading in its own frame.**

| Pad | Taxels | Grid | Reading |
|---|---|---|---|
| Thumb | 57 | 7 × 9 | `fx fy fz` |
| Index, middle, ring, pinky | 54 each | 8 × 7 | `fx fy fz` |
| Palm | 213 | 19 × 27 | `pressure` |

![Taxel layout and axes](images/tactile_axes.png)

**Axes.** Look at the pad with the fingertip up. +x points right, which is towards the thumb on the right hand and towards the little finger on the left hand; +y points to the fingertip; +z points out of the pad, at you. Every taxel has its own frame, which follows the curved surface.

**Readings.** `fx` and `fy` are positive along +x and +y. `fz` and `pressure` are positive when the pad is pressed, that is, along −z. To express a reading in the hand base, rotate `(fx, fy, −fz)` by the taxel's quaternion.

**Points.** `frame_id` is `{side}_hand_base_link`. Each point of the cloud is one taxel, in the same order in every message:

| Fields | Type | Meaning |
|---|---|---|
| `x y z` | float32 | Position in the hand base (m) |
| `qx qy qz qw` | float32 | Orientation in the hand base |
| `fx fy fz` (fingers) or `pressure` (palm) | float32 | Reading |
| `index` | uint16 | Taxel number within the pad, as in `tactile/layout` |
| `row` `col` | uint8 | Grid cell; row 0 is at the fingertip, column 0 on the left |

```python
import numpy as np
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory
from scipy.spatial.transform import Rotation

NUMPY = {1: "u1", 3: "<u2", 7: "<f4"}                  # foxglove.PackedElementField.NumericType

with open("recording.mcap", "rb") as f:
    reader = make_reader(f, decoder_factories=[DecoderFactory()])
    for _, _, message, cloud in reader.iter_decoded_messages(topics=["/hand/right/tactile/index/points"]):
        taxels = np.frombuffer(cloud.data, [(x.name, NUMPY[x.type]) for x in cloud.fields])
        position = np.stack([taxels[k] for k in ("x", "y", "z")], axis=1)                  # (54, 3), hand base
        rotation = Rotation.from_quat(np.stack([taxels[k] for k in ("qx", "qy", "qz", "qw")], axis=1))
        reading = np.stack([taxels["fx"], taxels["fy"], -taxels["fz"]], axis=1)            # note the sign of fz
        in_base = rotation.apply(reading)                                                  # (54, 3), hand base
```

**In the world**: compose with the wrist pose nearest in time, `T_world__taxel = T_world__{side}_hand_base_link · T_{side}_hand_base_link__taxel`.

**As an image**: `grid = np.full((rows, cols), np.nan); grid[taxels["row"], taxels["col"]] = taxels["fz"]`, with `rows` and `cols` from the table above.

**Timing.** Each pad publishes at its own rate with its own timestamps. The poses are those of the hand at the timestamp of the message.

### 7.2 Force

`/hand/{side}/force/{finger}/point` holds one point: the finger's resultant force, applied at the center of its pad. The fields are `x y z qx qy qz qw fx fy fz`, with the same axes and signs as above.

### 7.3 `tactile/layout`

The part of the geometry that never changes, for use without the clouds. For each pad: `rows`, `cols`, and per taxel `row`, `col`, `position` (m) and `orientation` (`[x, y, z, w]`) in the pad's frame, whose origin is the pad's center. The pose of that frame in the hand base is what `force/{finger}/point` carries.

The same layout ships with the SDK as `assets/taxels.json`, where each pad hangs on the frame `{side}_{pad}_pad_link` of the Aero UMI and Aero Hand URDFs.

## 8. Viewing

Open the file in [Foxglove](https://foxglove.dev) and import the layout that comes with the data, `aero_umi_layout.json`. It shows the cameras, touch, the 3D scene, and motion. It turns the right wrist picture by 180° for display, so both hands read the same way.

## 9. Versions

Every recording carries its format version: in the metadata record `dataset`, as `format_version`, and at the top of `calibration.yaml`. The version goes up whenever the layout of the file or the way its values are produced changes. The first number changes when code that reads the older files would no longer work.

| Version | Date | What is new |
|---|---|---|
| 1.1 | 2026-12-22 | A 6D pose for every taxel and for every finger's resultant force |

```python
with open("recording.mcap", "rb") as f:
    version = next(m.metadata["format_version"] for m in make_reader(f).iter_metadata() if m.name == "dataset")
```
