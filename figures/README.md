# Manuscript figures

Run:

```bash
MPLBACKEND=Agg .venv/bin/python scripts/make_figures.py
```

Every figure is exported as vector PDF, editable SVG, and 300-dpi PNG. The
`figures/data/` directory contains the exact CSV values used for plotting.
Figure captions are stored in `FIGURE_CAPTIONS.md`.

Negative timing differences consistently mean that adaptive control is faster.
Colors use the Okabe–Ito colorblind-safe palette.
