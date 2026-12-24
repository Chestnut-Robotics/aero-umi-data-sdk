# Aero UMI Data SDK

Read, plot and play Aero UMI recordings: human hands doing dexterous tasks, with four cameras, head and hand motion, finger joints and touch on one clock. One recording is one [MCAP](https://mcap.dev) file.

## The hardware: Aero

The recordings were captured with Aero, Chestnut Robotics' platform for learning dexterous manipulation from people. Aero pairs two devices that were designed together:

- **Aero UMI** is the wearable capture device, one on each hand. It measures the 15 finger joints and carries six touch pads, one on each fingertip and one on the palm, with about 500 sensing points per hand. Its wrist camera and tracker record the hand's view and its 6D pose.
- **Aero Hand** is our five-finger robot hand. It has the same 15 active joints as Aero UMI, and the same touch pads in the same places, so the recorded motion and touch carry over to the robot joint for joint.

In these recordings the demonstrator also wears a head unit with a stereo camera pair and a tracker. Every device runs on one shared clock.

Learn more on the [Aero project page](https://chestnut-robotics.github.io/aero-system/).

![The head camera and the Aero Hands moving as recorded, and a still pair of Aero UMI lit by the touch](docs/images/hands.png)

## Get the data

The recordings are shared through a data folder. If you have received its link, download any `.mcap` file from it; the README in the folder lists every recording. To ask for access, write to support@chestnut.bot.

## Start

```sh
pip install -r requirements.txt            # Python 3.10 or later
python examples/summary.py recording.mcap
```

| Example | What it does |
|---|---|
| `examples/summary.py` | Prints the task, topics, rates and cameras |
| `examples/view.py` | Plays the recording in 3D with [Rerun](https://rerun.io): the head camera and the Aero Hands moving as recorded, with fingers, touch and a trail of their path; a still pair of Aero UMI lit by the touch, with an arrow for each finger's force; the cameras and finger forces |
| `examples/make_page.py` | Makes a web page with the same 3D view, to open or share with nothing to install |
| `examples/plot_tactile.py` | Draws one moment: the wrist cameras, and every pad as an image with shear arrows |
| `examples/contacts.py` | Lists every contact: which finger, from when to when, and the strongest press |
| `examples/to_numpy.py` | Puts every stream on one clock and saves it as `.npz` for training code |
| `examples/to_lerobot.py` | Turns recordings into a [LeRobot](https://github.com/huggingface/lerobot) dataset, one episode each. Needs `pip install "lerobot[dataset]"` |
| `examples/labels.py` | Prints the labelled subtasks and actions with their times |
| `examples/add_taxels.py` | Writes a copy of a hand URDF with every taxel as a link |

![One moment of touch](docs/images/tactile.png)

## Look at it in a browser

```sh
python examples/make_page.py *.mcap -o page
python -m http.server 8000 --directory page        # then open http://localhost:8000
```

Choose a recording at the top, drag the timeline, and turn the hands with the mouse. The folder `page` is static, so any web host can serve it. The player is loaded from unpkg.com; add `--player` to serve it from the page itself.

![The viewer, the same in Rerun and on the web page: cameras and finger forces, the moving head camera and Aero Hands, and the still Aero UMI](docs/images/page.jpg)

## Look at it in Foxglove

Open the `.mcap` file in [Foxglove](https://foxglove.dev), then choose *Import from file…* in the layout menu and pick [`foxglove/aero_umi_layout.json`](foxglove/aero_umi_layout.json).

![The Foxglove layout](docs/images/foxglove.png)

| Page | What it shows |
|---|---|
| Overview | The four cameras, the scene in 3D, and a contact timeline |
| Cameras | The four pictures, larger |
| Touch | The wrist cameras, every pad as a touch map with shear arrows, and the force of each finger |
| Touch maps | All three force components of every sensing point |
| Touch curves | Force, highest reading and number of pressed points over time |
| 3D | The head, both hands, the cameras and every sensing point in one world frame |
| Motion | Wrist positions and finger joint angles |

The right wrist camera is mounted upside down. The layout turns its picture by 180° for display.

## Use it in your code

`umi_data.py` is the whole reader. Copy it into your project.

```python
import numpy as np
from umi_data import Recording, nearest, transform, vectors

rec = Recording("recording.mcap")

t_hand, T_world__hand = rec.pose("right_hand_base_link")        # (N,), (N, 4, 4)
t_joint, names, q = rec.joints("right")                         # (N,), 15 names, (N, 15) rad
t_touch, taxels = rec.tactile("right", "index")                 # (N,), (N, 54) taxels with named fields
t_force, force = rec.force("right", "index")                    # (N,), (N,) resultant of the finger
rec.actions()                                                   # labelled actions with their times

taxels["x"], taxels["fz"]                                       # position in the hand base, press
vectors(taxels)                                                 # (N, 54, 3) readings as vectors in the hand base

for t, image in rec.frames("right_wrist_camera_optical"):       # RGB, (720, 1280, 3)
    T = T_world__hand[nearest(t_hand, t)]                       # the hand at this frame
```

To put a point in the world into a camera:

```python
camera = rec.cameras["right_wrist_camera_optical"]
T_world__camera = T @ camera.T_parent__camera
pixel = camera.project(transform(np.linalg.inv(T_world__camera), point))
```

## The hands in 3D

[`assets/umi`](assets/umi) is the Aero UMI and [`assets/aero_hand`](assets/aero_hand) is the Aero Hand, our robot hand, each as a URDF with simplified shapes. Their joints have the names used in the recordings, so any URDF tool can play the recorded angles. `hand_model.py` does it with NumPy alone:

```python
from hand_model import Hand

umi, robot = Hand("right"), Hand("right", "aero_hand")
poses = umi.poses(names, q)                                     # {link: (N, 4, 4)} in the hand base
pad = poses["right_index_pad_link"]                             # the center of the index pad

target = robot.limit(names, q)                                  # the recorded motion as targets for the Aero Hand
tips = robot.poses(names, target)["right_index_tip_link"]
```

Both hands have the same 15 joints and nearly the same size, so the recorded angles drive the Aero Hand directly.

Both hands also carry the same tactile pads. Each pad hangs on a frame `{side}_{pad}_pad_link` in both URDFs, and the taxels on it are kept in one file, [`assets/taxels.json`](assets/taxels.json), the same as `tactile_layout.json` inside each recording. Load them only when you need them:

```python
umi = Hand("right", taxels=True)
taxels = umi.taxel_poses(umi.poses(names, q))                   # {pad: (N, taxels, 4, 4)} in the hand base
```

For a URDF tool that should show the taxels, write a copy of a hand with one fixed link per taxel:

```sh
python examples/add_taxels.py right --model aero_hand          # -> assets/aero_hand/right/hand_with_taxels.urdf
```

## Good to know

- Times are nanoseconds on one clock. Each stream has its own rate, so match streams by time, as `nearest` does.
- `T_A__B` is the pose of frame B in frame A. Quaternions are `x y z w`. Lengths are in metres.
- The calibration (`calibration.yaml`), the task description (`scene.json`) and the labels (`episode_000000.actions.json`) are stored inside each `.mcap` file as attachments. `Recording` reads them: see `rec.cameras`, `rec.scene` and `rec.actions()`. The labels are generated by a model.
- The right wrist camera is mounted upside down, so its images look inverted. They are stored as captured and match the calibration: use them as they are, and rotate them by 180° for display only.
- `fz` and `pressure` are positive when pressed and act along −z of the taxel. `vectors` takes care of the sign.

The full format is in [docs/FORMAT.md](docs/FORMAT.md).

## Versions

Every recording carries its format version: `rec.format_version`, also printed by `examples/summary.py`. The SDK has its own version, `umi_data.__version__`, whose first two numbers are the newest format it reads. **SDK 1.1.0 reads format 1.1.** It warns at a newer format and stops at one it cannot read. What changed is in [CHANGELOG.md](CHANGELOG.md).

## License

- Code: [Apache License 2.0](LICENSE).
- The Aero UMI and Aero Hand models in [`assets/`](assets): [PolyForm Internal Use License 1.0.0](assets/LICENSE).
- Recordings: the terms of use in the README of the data folder.

## Help and contact

Questions, bugs or ideas: open an issue in this repository, or write to support@chestnut.bot.

## Citation

If you use this data, please cite it as:

```bibtex
@misc{chestnut2026aeroumi,
  title  = {Aero UMI Data},
  author = {{Chestnut Robotics Inc.}},
  year   = {2026},
  url    = {https://github.com/Chestnut-Robotics/aero-umi-data-sdk}
}
```

The tasks come from ContactBench (https://jingyi-xiang.github.io/contactbench/); please cite it as well when you use them.
