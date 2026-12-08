# Dec 10 talk (3 minutes)

Course format: Zoom, 3 minutes, at most 3 slides after the team title slide in the shared class deck (Google Slides), due 2:00 PM ET on Dec 10. Any team member may be asked to explain any part of the code.

`slides-artifact/` is the source of the online deck (Slides artifact, https://claude.ai/artifact/WWpTU8T8yepZkSr2T9ATbs). It has exactly the three slides that go after the class's team title slide; there is no cover of our own. Each slide's speaker notes (`<aside>`) hold the script, about 95 words each (under 3 minutes at 100 words per minute).

1. `task`: the task, shown with `demo.mp4` (silent, 26 s): one episode (agent camera, left/right loudness, top view), then 8 random test episodes with unheard sounds fast-forwarded, then success on all 1,000 test episodes with unheard sounds (ours 92%, AV-Nav retrained 65%).
2. `results`: booktabs table in the style of the field's papers (method with numbered reference, references in the footer, no venue column), test SPL of the published methods (venue and year) and ours on Replica and Matterport3D, heard and never-heard sounds.
3. `ablation`: `ablation.png`, the unheard-sound ladder (one change at a time, test SPL, paired by seed) with the best published score as dashed lines; below it, the modern swaps that did not help.

## How each asset was made

- `demo.mp4`, `demo-poster.png`: `study/demo_cases.py rollout` (commit 4074107, job 30725295 on gpu4_dev, V100) ran the formal checkpoints `runs/v100-5m-v1/bin_gru2_map-101/best.pth` (ours, Replica never-heard) and `runs/screen-5m-v1/baseline-101/best.pth` (AV-Nav retrained) on 8 episodes drawn uniformly at random (`--pick-seed 0`) from `splits/LATEST/test_paired_unheard.json.gz`, with the formal decoding (actions sampled at temperature 1). Ours reached 8/8 (16-308 steps). The AV-Nav seed-101 checkpoint also reached these 8, in more steps on most (it reaches the same 8 in the formal test as well), so the clip shows ours only and ends with the full-test success rates. `study/demo_compose.py` drew the clip on CPU (hero episode apartment_1 / 22173). Rollouts and drafts: `/gpfs/scratch/th3482/projects/soundspaces_avnav/runs/demo-cases-v1/`.
- `ablation.png`: `presentation/make_figures.py`, which reads the ladder from `study/final_table.py` (single source of the numbers).
- Table numbers: README section 1 (published numbers from each paper; ours from `study/final_table.py`). The "Ours" row uses the configuration chosen on validation for each column: the spectrogram CNN is kept for heard sounds, binaural cues only for never-heard sounds (see the README ablation).
