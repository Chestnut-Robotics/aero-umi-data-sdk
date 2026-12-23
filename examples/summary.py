"""Print what is in a recording.    python examples/summary.py recording.mcap"""
import sys

import _path  # noqa: F401
from umi_data import FINGERS, SIDES, Recording, __version__

rec = Recording(sys.argv[1])
print(f"Task      {rec.scene['description']}")
print(f"Format    {rec.format_version} (read with umi_data {__version__})")
print(f"Duration  {rec.duration:.1f} s")
print("\nTopics")
for topic, count in rec.topics.items():
    print(f"  {topic:42s} {count:6d} messages" + (f"  {count / rec.duration:5.0f} Hz" if count > 1 else "  constant"))
print("\nCameras")
for c in rec.cameras.values():
    print(f"  {c.frame:28s} {c.width}x{c.height}, fixed to {c.parent}")
print("\nLargest fz of each finger's resultant force")
for side in SIDES:
    peaks = {f: rec.force(side, f)[1] for f in FINGERS}
    print(f"  {side:6s}" + "".join(f" {f} {p['fz'].max() if len(p) else float('nan'):4.0f}  " for f, p in peaks.items()))
