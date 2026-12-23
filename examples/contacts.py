"""List every contact in one or more recordings: which finger touched, when, and how hard. Use it to find clips.

    python examples/contacts.py *.mcap -o contacts.csv

One row per contact: recording, hand, pad, start and end (seconds from the start of the recording), seconds,
peak (highest taxel reading), peak_at (seconds), taxels (most taxels pressed at once).
A contact starts when a taxel reads above --on and ends when all are below half of it. Breaks shorter than 0.1 s are joined.
"""
import argparse
import csv
from pathlib import Path

import _path  # noqa: F401
from umi_data import PADS, SIDES, Recording, press

JOIN, SHORTEST = 0.1, 0.05         # seconds


def contacts(t, reading, on=10.0):
    """[(first, last) sample] of every contact. t: (N,) seconds, reading: (N, taxels)."""
    top = reading.max(1)
    found, start = [], None
    for i, v in enumerate(top):
        if start is None and v > on:
            start = i
        elif start is not None and v < on / 2:
            found.append([start, i - 1])
            start = None
    if start is not None:
        found.append([start, len(top) - 1])
    joined = []
    for a, b in found:
        if joined and t[a] - t[joined[-1][1]] < JOIN:
            joined[-1][1] = b
        else:
            joined.append([a, b])
    return [(a, b) for a, b in joined if t[b] - t[a] >= SHORTEST]


def table(path, on=10.0):
    rec, rows = Recording(path), []
    for side in SIDES:
        for pad in PADS:
            t, a = rec.tactile(side, pad)
            if not len(t):
                continue
            t, reading = (t - rec.start) / 1e9, press(a).astype(float)
            for i, j in contacts(t, reading, on):
                part = reading[i:j + 1]
                at = part.max(1).argmax()
                rows.append(dict(recording=Path(path).name, hand=side, pad=pad, start=round(t[i], 3), end=round(t[j], 3), seconds=round(t[j] - t[i], 3),
                                 peak=round(part.max(), 1), peak_at=round(t[i + at], 3), taxels=int((part > on).sum(1).max())))
    return sorted(rows, key=lambda r: r["start"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("-o", "--out", default="contacts.csv")
    ap.add_argument("--on", type=float, default=10.0, help="reading that counts as a contact (default 10)")
    args = ap.parse_args()
    rows = [r for path in args.recordings for r in table(path, args.on)]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["recording", "hand", "pad", "start", "end", "seconds", "peak", "peak_at", "taxels"])
        w.writeheader()
        w.writerows(rows)
    for path in args.recordings:
        mine = [r for r in rows if r["recording"] == Path(path).name]
        print(f"{Path(path).name}: {len(mine)} contacts")
        for side in SIDES:
            n = {p: [r for r in mine if r["hand"] == side and r["pad"] == p] for p in PADS}
            print(f"  {side:5s} " + "  ".join(f"{p} {len(v)} ({sum(r['seconds'] for r in v):.1f} s)" for p, v in n.items() if v))
    print(args.out)
