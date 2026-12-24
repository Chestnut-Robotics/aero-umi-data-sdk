"""Draw one moment: both wrist cameras, and every pad as an image with the shear of each taxel as an arrow.

    python examples/plot_tactile.py recording.mcap [--time SECONDS] [-o tactile.png]

Without --time it takes the moment with the hardest press.
"""
import argparse

import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from umi_data import PADS, SIDES, Recording, nearest, press

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("recording")
ap.add_argument("--time", type=float, help="seconds from the start")
ap.add_argument("-o", "--out", default="tactile.png")
args = ap.parse_args()

rec = Recording(args.recording)
data = {(s, p): rec.tactile(s, p) for s in SIDES for p in PADS}
data = {k: v for k, v in data.items() if len(v[0])}
if args.time is None:
    best = max(data, key=lambda k: press(data[k][1]).sum(1).max())
    now = data[best][0][press(data[best][1]).sum(1).argmax()]
else:
    now = rec.start + int(args.time * 1e9)

taxels = {k: v[nearest(t, now)] for k, (t, v) in data.items()}
top = max(press(a).max() for a in taxels.values()) or 1

fig = plt.figure(figsize=(15, 6.6), layout="constrained")
for row, (side, sub) in enumerate(zip(SIDES, fig.subfigures(2, 1))):
    axes = sub.subplot_mosaic([["camera", "thumb", "index", "middle", "ring", "pinky", "palm"]], width_ratios=[4.4, 1.3, 1, 1, 1, 1, 2])
    image = min(rec.frames(f"{side}_wrist_camera_optical"), key=lambda f: abs(f[0] - now))[1]
    axes["camera"].imshow(image[::-1, ::-1] if side == "right" else image)       # the right one is mounted upside down
    for pad in PADS:
        ax = axes[pad]
        ax.set_title(pad)
        ax.axis("off")
        if (side, pad) not in taxels:
            continue
        a, layout = taxels[side, pad], rec.layout[side]["pads"][pad]
        # the pad as an image: row 0 is at the fingertip, column 0 on the left
        grid = np.full((layout["rows"], layout["cols"]), np.nan)
        grid[a["row"], a["col"]] = press(a)
        pixels = ax.imshow(grid, cmap="viridis", vmin=0, vmax=top)
        if pad != "palm":                                                        # fx points right, fy up to the fingertip
            on = a["fz"] > 0.05 * top
            ax.quiver(a["col"][on], a["row"][on], a["fx"][on], a["fy"][on], color="white", angles="uv", pivot="tail", scale=top / 3, scale_units="x", width=0.018)
    axes["camera"].set_title(f"{side} hand")
    axes["camera"].axis("off")
    sub.colorbar(pixels, ax=list(axes.values()), shrink=0.6, label="fz, palm: pressure")
fig.suptitle(f"{rec.scene['description']}\n{(now - rec.start) / 1e9:.2f} s")
fig.savefig(args.out, dpi=110)
print(args.out)
