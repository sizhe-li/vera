# PushT results in this folder

Two runs of the paper's PushT protocol: the 16 start states of Table 1, 10 repeats each, 200 steps,
success when `max_reward >= 0.9`. Both were made with the released `pusht-dfot` planner and `pusht-idm`
IDM, following [docs/PUSHT_REPRODUCTION.md](../../docs/PUSHT_REPRODUCTION.md). The files hold the
outcome of each episode, not the server settings.

| File | Episodes | Succeeded | Mean max_reward | Videos |
|---|---|---|---|---|
| `wide_aligned_repro_shipped.jsonl` | 160 | 144 (90.0%) | 0.941 | all 160 episodes, in `videos/` |
| `wide_aligned_repro_FINAL.jsonl` | 160 | 143 (89.4%) | 0.962 | none |

The file names come from the first release: `_shipped` is the run with videos and `_FINAL` is the
second run.

How the 16 start states were chosen is in
[docs/PUSHT_REPRODUCTION.md](../../docs/PUSHT_REPRODUCTION.md#the-16-start-states). Success here means
at least 73.8% overlap with the goal within 200 steps.

The planner's sampler was not seeded in these runs, so the outcomes of the two runs differ in 25 of the
160 episodes. The run behind the paper's PushT number (92.5%, 148 of 160) is not in this repository.

Each row has `frame_idx` (the start state), `repeat`, `max_reward` (the episode's peak of
`clip(coverage / 0.82, 0, 1)`), `coverage` (`min(max_reward, 1) * 0.82`, so it is capped at 0.82) and
`success`. The environment ended an episode once coverage passed 0.82, so the gym-pusht rule
(coverage above 0.95) cannot be scored from these files.

`viewer.html` shows the first file with its videos. `videos/state_<frame>_rep<k>.mp4` is the policy
view of every episode, failures included. Rebuild the page with:

```bash
python examples/build_pusht_viewer.py \
    --results examples/results/wide_aligned_repro_shipped.jsonl \
    --also examples/results/wide_aligned_repro_FINAL.jsonl \
    --root examples --out examples/results/viewer.html \
    --title "VERA PushT reproduction — 160 episodes"
cd examples && python -m http.server 8000   # then open http://localhost:8000/results/viewer.html
```

For new results, use the seeded evaluation in [docs/EVALUATION.md](../../docs/EVALUATION.md).
