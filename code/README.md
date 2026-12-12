# Chance-Constrained Optimization of the Paragliding Take-off Direction

Code for the CSE 413 term paper. Every number, table and figure in the paper is produced by the scripts below.

## Requirements

Python 3.9 or newer:

```bash
pip install -r requirements.txt
```

## Data

`../Badem Agaci Take-off Veri Tablosu 60 satir.xlsx`

- **Videolar sheet:** take-off records. Rows 2–21 were measured frame by frame from take-off videos at the site (Not column "Gerçek video"); row 1 is a video without a measured run length and is skipped. Rows 22–60 were generated with an AI assistant from a local pilot's description of the site (`python3 generate_takeoff_data.py 39 2026`).
- **Kanatlar sheet:** wing areas and certified weight ranges, taken from the manufacturer specifications.
- **Saha sheet:** site altitude, aspect and slope.

## Run order

Each step reads the output of the previous one.

| Step | Command | Output | Paper |
|---|---|---|---|
| 1 | `python3 calibrate.py` | `params.json`, `calibration_fit.json` | Table I, Fig. 2–3 |
| 1b | `python3 data_check.py` | `data_check.json` (about 1 min) | Section VI-A, video records alone vs all records |
| 2 | `python3 optimize.py` | `results.json` (about 1 min) | Tables II–III, Fig. 4–6 |
| 2b | `python3 failure_breakdown.py` | `failure_breakdown.json` (about 1 min) | Section VI-C, failures by cause and wind |
| 3 | `python3 sensitivity.py` | `sensitivity.json` (about 5 min, all cores) | Table V |
| 4 | `python3 recommend_examples.py` | `recommend_examples.json` (about 5 min) | Table IV |
| 5 | `python3 plots.py` | `../figures/*.png` | Fig. 2–6 |
| 6 | `python3 video_frame_figure.py` | `../figures/0_video_frames.png` | Fig. 1 |
| 7 | `python3 graphical_abstract.py` | `../figures/graphical_abstract.png`, `.pdf` | Graphical abstract |

## Recommendation for one pilot

```bash
python3 recommend.py --wind 6 --compass 90 --wing "Sky Gaia 3 L" --pilot 75
python3 recommend.py --list-wings
```

Angles: `--dir` is measured in degrees from east, positive towards south. `--compass` is the usual bearing from north.

## Files

| File | Content |
|---|---|
| `sim.py` | Point-mass take-off simulator; loads `params.json` |
| `calibrate.py` | Fits the five simulator parameters to the data sheet; 5-fold and leave-one-pilot-out cross-validation; error on the video rows, also with the model fitted on the AI rows only |
| `data_check.py` | Calibration on the 20 video records alone vs all records: cross-validation and bootstrap stability of the parameters |
| `failure_breakdown.py` | Splits the test failures of the three plans by cause (crosswind, runway) and by wind class and direction |
| `optimize.py` | Wind scenarios (SAA), fixed plan and decision rule; grid search, Nelder–Mead, CMA-ES; test on new scenarios |
| `sensitivity.py` | Re-optimizes the rule under 16 changed assumptions |
| `recommend.py` | Heading for a given wing, take-off weight and wind, with an independent risk check |
| `recommend_examples.py` | Examples and seed-stability check for the recommendation tool |
| `plots.py`, `video_frame_figure.py`, `graphical_abstract.py` | Figures |
| `generate_takeoff_data.py` | AI-assisted generator of the take-off records |
| `archive/` | Earlier versions, kept for reference |
