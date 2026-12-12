# Chance-Constrained Optimization of the Paragliding Take-off Direction

CSE 413 Optimization term project (Akdeniz University, Fall 2026), Bedia Ayseki.

The project chooses the take-off run direction at the Badem Ağacı launch site (Antalya) under wind uncertainty. It is a chance-constrained stochastic program solved by sample average approximation, comparing grid search, Nelder–Mead and CMA-ES, with a four-parameter decision rule that adapts the heading to the observed wind.

| Folder / file | Content |
|---|---|
| `code/` | Simulator, calibration, optimization, sensitivity analysis, recommendation tool and figure scripts. See `code/README.md` for the run order. |
| `figures/` | Figures of the paper and the graphical abstract |
| `Badem Agaci Take-off Veri Tablosu 60 satir.xlsx` | Data: 20 take-off records measured from videos, 39 AI-generated records, wing specifications, site data |
| `Screenshot 2026-12-12 at 12.43.*.png` | Two video frames used for Fig. 1 |
| `Paper - IEEE (preview).pdf` | The paper |

Quick start:

```bash
pip install -r code/requirements.txt
cd code
python3 calibrate.py && python3 optimize.py
```
