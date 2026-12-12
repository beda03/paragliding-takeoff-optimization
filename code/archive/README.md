# Earlier versions (for reading only)

| File | What it was |
|---|---|
| optimize_v1.py, results_v1.json | First version: fixed plan, 160 scenarios, gust phase identical in every scenario, bound penalty always zero |
| optimize_v2.py, results_v2.json | Fixed plan with the bugs fixed, 1000 scenarios, before the decision rule |
| calibrate_v1.py, sim_v1.py | First calibration (read the generator, not the Excel sheet) and the simulator with hard-coded parameters |

The results_v*.json files are the archived outputs. Rerunning the scripts does **not** reproduce
them: the current sim.py loads params.json from the new calibration, and the scripts expect to sit
next to sim.py. If you run them anyway they write results_v1_rerun.json / results_v2_rerun.json, so
the current results.json is never overwritten.
