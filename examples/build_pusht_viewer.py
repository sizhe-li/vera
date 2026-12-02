"""Build a static HTML viewer for the PushT reproduction videos.

Reads a results jsonl (rows with frame_idx, repeat, max_reward, success,
video_path) and emits a self-contained-except-videos HTML page: one block per
start state, with the recorded reason the state is among the paper's start
states, and one video tile per repeat, pass/fail colored. Videos are
referenced by relative path (NOT base64-embedded — at ~160 videos that would
make an unusable multi-hundred-MB single file) so serve this page from the
same root the video paths are relative to, e.g.:

  python examples/build_pusht_viewer.py \
      --results examples/results/wide_aligned_repro_shipped.jsonl \
      --also examples/results/wide_aligned_repro_FINAL.jsonl \
      --root examples \
      --out examples/results/viewer.html
  cd examples && python -m http.server 8000
  # open http://localhost:8000/results/viewer.html
"""
import argparse
import html
import json
from pathlib import Path

# How each of the 16 Table 1 start states came to be included.
PAPER_START_NOTES = {
    **{s: "included because it had scored at least 90% in an earlier evaluation run"
       for s in (2590, 2849, 6477, 10622, 11140, 11658, 16322, 18653, 23058, 25130)},
    **{s: "included because it had scored below 90% in an earlier evaluation run"
       for s in (17099, 19171)},
    **{s: "no reason recorded" for s in (9585, 12176, 19949, 25389)},
}
PAPER_STARTS = (
    "How these 16 start states were chosen is in docs/PUSHT_REPRODUCTION.md, section "
    "\"The 16 start states\"; each block below names the recorded reason for its state. Success "
    "here means at least 73.8% overlap with the goal within 200 steps."
)
SUCCESS_RULE = (
    "An episode succeeds when its max_reward, the peak of clip(coverage / 0.82, 0, 1), "
    "reaches 0.9, that is, when the block covers at least 73.8% of the goal. The environment "
    "ended an episode once coverage passed 0.82, so the gym-pusht rule (coverage above 0.95) "
    "cannot be scored from these runs. The planner's sampler was not seeded, so repeats and "
    "reruns differ."
)

p = argparse.ArgumentParser()
p.add_argument("--results", required=True, help="jsonl with video_path per episode")
p.add_argument("--also", action="append", default=[],
               help="another results jsonl of the same protocol; its success count is listed")
p.add_argument("--root", required=True, help="dir the output HTML will be served relative to")
p.add_argument("--out", required=True)
p.add_argument("--title", default="PushT reproduction — episode viewer")
args = p.parse_args()

rows = [json.loads(l) for l in Path(args.results).read_text().splitlines() if l.strip()]
root = Path(args.root).resolve()
out_path = Path(args.out)

by_state = {}
for r in rows:
    by_state.setdefault(r["frame_idx"], []).append(r)
for state in by_state:
    by_state[state].sort(key=lambda r: r["repeat"])


def rel_video(row):
    vp = row.get("video_path")
    if not vp:
        return None
    if not Path(vp).is_absolute():
        # already relative-to-the-jsonl's-directory by construction (e.g. the
        # flattened "videos/state_N_repK.mp4" shipped layout) — use as-is,
        # since resolving it against the CWD would silently point nowhere.
        return vp
    try:
        return str(Path(vp).resolve().relative_to(out_path.resolve().parent))
    except ValueError:
        # fall back to relative-to-root if the viewer isn't nested under root's parent
        try:
            return "../" + str(Path(vp).resolve().relative_to(root))
        except ValueError:
            return None


n = len(rows)
succ = sum(r["success"] for r in rows)
sr = 100.0 * succ / n if n else 0.0
tp = 100.0 * sum(r["max_reward"] for r in rows) / n if n else 0.0

n_repeats = max(len(eps) for eps in by_state.values()) if by_state else 0
other_runs = []
for path in args.also:
    o_rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    other_runs.append((Path(path).name, sum(r["success"] for r in o_rows), len(o_rows)))

CSS = """
:root {
  --bg: #0b0d12; --panel: #12151c; --panel2: #171b24; --line: #232838;
  --text: #e7e9ee; --muted: #8b93a7; --accent: #6ea8fe;
  --ok: #34d399; --ok-bg: #0f2a20; --fail: #f87171; --fail-bg: #2a1214;
}
@media (prefers-color-scheme: light) {
  :root { --bg:#f6f7fb; --panel:#fff; --panel2:#f0f2f7; --line:#e3e6ee;
    --text:#171a21; --muted:#5c6470; --accent:#2f6fed;
    --ok:#0a8f5b; --ok-bg:#e6f7ef; --fail:#c22; --fail-bg:#fdeceb; }
}
:root[data-theme="dark"] { color-scheme: dark; }
:root[data-theme="light"] { color-scheme: light; }
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 15px/1.5 -apple-system, "Inter", "Segoe UI", sans-serif;
}
header {
  padding: 28px 32px 20px; border-bottom: 1px solid var(--line);
  position: sticky; top: 0; background: var(--bg); z-index: 5;
}
h1 { font-size: 1.35rem; margin: 0 0 6px; font-weight: 650; letter-spacing: -0.01em; }
.summary { color: var(--muted); font-size: 0.92rem; }
.summary b { color: var(--text); font-variant-numeric: tabular-nums; }
.legend { display: flex; gap: 18px; margin-top: 12px; flex-wrap: wrap; }
.legend span { display: inline-flex; align-items: center; gap: 6px; font-size: 0.82rem; color: var(--muted); }
.dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
main { padding: 8px 32px 60px; max-width: 1400px; margin: 0 auto; }
.about { margin: 22px 0 8px; max-width: 900px; color: var(--muted); font-size: 0.9rem; }
.about p { margin: 0 0 10px; }
.state-block { margin-bottom: 26px; }
.state-head {
  display: flex; align-items: baseline; gap: 10px; margin-bottom: 8px;
}
.state-head .sid { font-variant-numeric: tabular-nums; font-weight: 650; font-size: 0.95rem; }
.state-head .stat { color: var(--muted); font-size: 0.82rem; font-variant-numeric: tabular-nums; }
.state-head .why { color: var(--muted); font-size: 0.82rem; }
.grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
  gap: 10px;
}
.tile {
  background: var(--panel); border: 1px solid var(--line); border-radius: 10px;
  overflow: hidden;
}
.tile video, .tile .novid {
  width: 100%; aspect-ratio: 1 / 1; display: block; background: #000; object-fit: contain;
}
.tile .novid {
  display: flex; align-items: center; justify-content: center;
  color: var(--muted); font-size: 0.78rem; background: var(--panel2);
}
.tile .meta {
  display: flex; justify-content: space-between; align-items: center;
  padding: 6px 9px; font-size: 0.78rem; font-variant-numeric: tabular-nums;
}
.tile.ok .meta { background: var(--ok-bg); color: var(--ok); }
.tile.fail .meta { background: var(--fail-bg); color: var(--fail); }
.tile .rep { color: var(--muted); }
"""

parts = [
    "<!DOCTYPE html>\n"
    '<html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width, initial-scale=1">'
    f"<title>{html.escape(args.title)}</title><style>{CSS}</style></head><body>"
]
parts.append("<header><h1>PushT reproduction — episode viewer</h1>")
parts.append(
    f'<div class="summary"><b>{n}</b> episodes ({len(by_state)} start states × {n_repeats} repeats) '
    f'&nbsp;·&nbsp; <b>{succ}</b> of {n} succeeded (<b>{sr:.1f}%</b>) &nbsp;·&nbsp; '
    f'mean max_reward <b>{tp:.1f}%</b></div>'
)
parts.append(
    '<div class="legend">'
    '<span><i class="dot" style="background:var(--ok)"></i>success</span>'
    '<span><i class="dot" style="background:var(--fail)"></i>failure</span>'
    "</div></header><main>"
)

parts.append(f'<div class="about"><p>{html.escape(PAPER_STARTS)}</p><p>{html.escape(SUCCESS_RULE)}</p>')
if other_runs:
    listed = "; ".join(f"{html.escape(name)}: {k} of {m}" for name, k, m in other_runs)
    parts.append(f"<p>Other runs of the same protocol: {listed}.</p>")
parts.append("</div>")

for state in sorted(by_state):
    eps = by_state[state]
    s = sum(r["success"] for r in eps)
    why = PAPER_START_NOTES.get(state, "not one of the paper's start states")
    parts.append('<div class="state-block">')
    parts.append(
        f'<div class="state-head"><span class="sid">state {state}</span>'
        f'<span class="stat">{s}/{len(eps)} success</span>'
        f'<span class="why">{html.escape(why)}</span></div>'
    )
    parts.append('<div class="grid">')
    for r in eps:
        cls = "ok" if r["success"] else "fail"
        vrel = rel_video(r)
        if vrel:
            # preload="metadata" (not "none"): decodes just the first frame so idle
            # tiles show real content instead of a black box, without eagerly
            # downloading all 160 videos on page load.
            media = f'<video src="{html.escape(vrel)}" muted loop playsinline preload="metadata" onmouseover="this.play()" onmouseout="this.pause()"></video>'
        else:
            media = '<div class="novid">no video</div>'
        parts.append(
            f'<div class="tile {cls}">{media}'
            f'<div class="meta"><span class="rep">rep {r["repeat"]}</span>'
            f'<span>{r["max_reward"]:.3f}</span></div></div>'
        )
    parts.append("</div></div>")

parts.append("</main></body></html>")

out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text("".join(parts), encoding="utf-8")
print(f"wrote {out_path} ({len(rows)} episodes, {sum(1 for r in rows if rel_video(r))} with video)")
