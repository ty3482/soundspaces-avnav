# Dec 10 talk (3 minutes)

Source of the online deck (Slides artifact). Paste slides `setup`, `result`, `lesson` after the team title slide in the class deck; `cover` is for our own copy only. Numbers come from `final_report/data/results.json` (sampled and greedy evaluation of the 18 formal runs). `task-view.png` is a frame of the seed-101 demo.

`greedy-vs-sampled.mp4` (13 s, 1280x720): the same seed-101 baseline checkpoint on the same unheard test episode (apartment_1 / 15688), greedy actions left and sampled actions right. The episode is the first of a rule-based candidate list (greedy times out, sampled succeeds within 40 moves, shortest first); rendered by `study/demo_pair.py` from commit e7be252.
