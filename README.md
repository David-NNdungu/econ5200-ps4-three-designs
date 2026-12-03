# Three Designs, One Question — ECON 5200 PS4

I evaluate a simulated job-placement programme using covariate adjustment, instrumental variables and fuzzy regression discontinuity. I compare each estimate with its own true target, then defend fuzzy RD while acknowledging substantial uncertainty.

## Files

- `Econ_5200_PS4.ipynb`: executed analysis, diagnostics, specification curve and board memo.
- `src/identification.py`: shared estimator interface and valid-design recovery assertions.
- `ai-appendix.md`: assistance record and both Phase 4 prompt-and-response versions.
- `Econ_5200_PS4.html`: readable export with saved results and figures.
- `results/` and `figures/`: reproducible numerical outputs and charts.
- `requirements.txt`: package versions used for verification.

## Run

Open the notebook in Google Colab and select **Runtime → Restart session and run all**. Setup installs missing packages and writes the estimator module, so the notebook can run independently. No external dataset, API key or Drive mount is needed. Earnings are in thousands of dollars per year; the seed is fixed at 42.

For local Python, install `requirements.txt` and run the notebook from this folder. To check the module alone, run `python src/identification.py`.

## Submission

Upload the notebook, `ai-appendix.md` and `src/identification.py` on Canvas. Keep these files under `Problem Set 4/` in my GitHub portfolio. The final notebook code cell traces every planted parameter and memo number to its source.
