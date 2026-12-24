"""Write a copy of a hand URDF with one fixed link per taxel, for tools that should show the taxels.

    python examples/add_taxels.py right                   # Aero UMI, right hand -> hand_with_taxels.urdf
    python examples/add_taxels.py left --model aero_hand -o left_aero_hand.urdf

The taxels come from assets/taxels.json and hang on the {side}_{pad}_pad_link frames. The copy is written next to the
original URDF so that its mesh paths still work, unless -o names another place.
"""
import argparse

import _path  # noqa: F401
from hand_model import ASSETS, load_taxels
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("side", choices=["left", "right"])
ap.add_argument("--model", choices=["umi", "aero_hand"], default="umi")
ap.add_argument("--radius", type=float, default=0.0004, help="radius of the sphere drawn at each taxel, metres")
ap.add_argument("-o", "--out")
args = ap.parse_args()

folder = ASSETS / args.model / args.side
urdf = (folder / "hand.urdf").read_text()
lines = []
for pad, poses in load_taxels(args.side).items():
    for i, T in enumerate(poses):
        name = f"{args.side}_{pad}_taxel_{i:03d}"
        x, y, z = T[:3, 3]
        r, p, w = Rotation.from_matrix(T[:3, :3]).as_euler("xyz")
        lines.append(f'  <link name="{name}"><visual><geometry><sphere radius="{args.radius}"/></geometry></visual></link>\n'
                     f'  <joint name="{name}" type="fixed"><parent link="{args.side}_{pad}_pad_link"/><child link="{name}"/>'
                     f'<origin xyz="{x:.6f} {y:.6f} {z:.6f}" rpy="{r:.6f} {p:.6f} {w:.6f}"/></joint>\n')
out = args.out or folder / "hand_with_taxels.urdf"
open(out, "w").write(urdf.replace("</robot>", "".join(lines) + "</robot>"))
print(f"{len(lines)} taxels -> {out}")
