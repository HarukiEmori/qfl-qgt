# Campaign `demonstration-reimei-E` (first design): stopped after 7 of 10 rounds

This campaign belongs to the first design of the demonstration of the second revision (`plans/demonstration.md`).
It was started on 2026-12-02 and stopped on the same day after 7 complete rounds; the 18 jobs of round 8 that were
still queued or running were cancelled (4 jobs of round 8 had completed and were not downloaded).  The design was then
revised (`plans/demonstration2.md`).

- `cache/` holds the job log and the shot tables of all downloaded jobs.
- `demonstration-seed*.npz` and `summary.json` are the results of the 7 complete rounds, replayed from the cache with
  `python scripts/run_emulator.py --backend nexus --device reimei-E --name demonstration-reimei-E --cached-only --rounds 7 --no-eval`.
  The models were not evaluated on the emulator.
- `../demonstration-reimei-E-summary.json` is the analysis of these rounds (`scripts/demonstration_summary.py`).
