"""Make a web page that plays recordings in 3D in the browser, with nothing to install.

    python examples/make_page.py a.mcap b.mcap -o page
    python -m http.server 8000 --directory page        # then open http://localhost:8000

The folder is static: put it on any web host. The player itself (Rerun) is loaded from a public CDN, or, with
--player FOLDER, from a copy of the npm package @rerun-io/web-viewer that is placed in the page.
"""
import argparse
import html
import json
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import _path  # noqa: F401
import rerun as rr
from umi_data import Recording
from view import blueprint, log_recording

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title>
<style>
  :root {{ --ink: #20242c; --soft: #667085; --line: #dfe3ea; --mark: #b5442f }}
  * {{ box-sizing: border-box }}
  body {{ margin: 0; height: 100dvh; display: grid; grid-template-rows: auto 1fr; font: 14px/1.45 system-ui, sans-serif; color: var(--ink); background: #fff }}
  header {{ display: flex; gap: 10px 24px; align-items: center; flex-wrap: wrap; padding: 10px 16px; border-bottom: 1px solid var(--line) }}
  h1 {{ font-size: 16px; margin: 0 }}
  select {{ font: inherit; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px; background: #fff; max-width: min(640px, 100%) }}
  select:focus-visible {{ outline: 2px solid var(--mark) }}
  .key {{ display: flex; gap: 6px; align-items: center; color: var(--soft); margin-left: auto }}
  .bar {{ width: 72px; height: 8px; border-radius: 4px; background: linear-gradient(90deg, #5d6a80, #f2a100, #e02020) }}
  main {{ position: relative; min-height: 0; overflow: hidden }}
  #player {{ height: 100% }}
  #player canvas {{ display: block }}
  #note {{ position: absolute; inset: 0; display: grid; place-items: center; text-align: center; padding: 24px; color: var(--soft); background: #f6f7f9; z-index: 1 }}
  #note[hidden] {{ display: none }}
</style></head><body>
<header><h1>{title}</h1><label>Recording <select id="pick"></select></label>
<div class="key">Touch: light <span class="bar"></span> hard. Drag to turn the hands, scroll to zoom.</div></header>
<main><div id="note" role="status">Loading the player and the recording…</div><div id="player"></div></main>
<script type="module">
const CLIPS = {clips};
const pick = document.getElementById("pick"), note = document.getElementById("note"), box = document.getElementById("player");
for (const [i, c] of CLIPS.entries()) pick.add(new Option(`${{c.task}} (${{c.seconds}} s)`, i));
const wanted = CLIPS.findIndex((c) => c.name === decodeURIComponent(location.hash.slice(1)));
pick.value = Math.max(0, wanted);
let viewer, turn = 0;
const fail = (e) => {{ console.error(e); note.hidden = false; note.textContent = "The recording could not be opened. Try a current version of Chrome, Edge, Firefox or Safari."; }};
async function show() {{
  const mine = ++turn, clip = CLIPS[pick.value];
  history.replaceState(null, "", "#" + encodeURIComponent(clip.name));
  note.hidden = false;
  note.textContent = `Loading the player and the recording (${{clip.mb}} MB)…`;
  try {{
    const {{ WebViewer }} = await import({player});
    viewer?.stop();
    box.replaceChildren();
    const v = viewer = new WebViewer();
    v.on("recording_open", async () => {{
      if (mine === turn) await v.setTime({{ timeline: "time", playState: "playing" }}).catch(console.warn);
    }});
    note.hidden = true;                                   // the player shows its own progress from here
    await v.start(new URL(clip.file, location.href).href, box, {{ width: "100%", height: "100%", hideWelcomeScreen: true, theme: "light", analytics: "off" }});
  }} catch (e) {{ if (mine === turn) fail(e); }}
}}
pick.addEventListener("change", show);
show();
</script></body></html>
"""


def one(path, out):
    rec = Recording(path)
    name = Path(path).stem
    file = Path(out) / "data" / f"{name}.rrd"
    stream = rr.RecordingStream("aero_umi_data", recording_id=name)
    with stream:
        stream.save(file)
        rr.send_blueprint(blueprint(rec))
        log_recording(rec)
    stream.disconnect()
    return {"name": name, "file": f"data/{file.name}", "task": rec.scene.get("description", name), "seconds": round(rec.duration), "mb": round(file.stat().st_size / 1e6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recordings", nargs="+")
    ap.add_argument("-o", "--out", default="page")
    ap.add_argument("--title", default="Aero UMI Data")
    ap.add_argument("--player", help="folder of the npm package @rerun-io/web-viewer, to serve the player from the page itself")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    player = f"https://unpkg.com/@rerun-io/web-viewer@{rr.__version__}/index.js"
    if args.player:
        (out / "player").mkdir(exist_ok=True)
        for f in ("index.js", "re_viewer.js", "re_viewer_bg.wasm"):
            shutil.copy(Path(args.player) / f, out / "player" / f)
        player = "./player/index.js"
    with ProcessPoolExecutor(2) as pool:
        clips = list(pool.map(one, args.recordings, [str(out)] * len(args.recordings)))
    data = json.dumps(clips).replace("<", "\\u003c")
    (out / "index.html").write_text(PAGE.format(title=html.escape(args.title), clips=data, player=json.dumps(player)))
    for c in clips:
        print(c["file"], c["mb"], "MB")
    print(out / "index.html")
