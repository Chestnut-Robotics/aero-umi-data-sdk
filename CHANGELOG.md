# Changelog

The first two numbers of the SDK version are the newest recording format it reads. What is new in each format is in [docs/FORMAT.md](docs/FORMAT.md), section 9.

## 1.1.0 (2026-12-23)

- Reads recording format 1.1.
- `umi_data.__version__` and `Recording.format_version`. The reader checks the format when it opens a recording.
- `to_numpy.py` and `to_lerobot.py` save both versions with their output.
- `view.py` and the web page: the head camera and the Aero Hands move through space as recorded, with a trail of their path, moving fingers and lit taxels; a still pair of Aero UMI shows the touch and each finger's force as an arrow. Dark background.
- Taxels for the Aero UMI and the Aero Hand: `assets/taxels.json`, `Hand(..., taxels=True)` and `examples/add_taxels.py`. The Aero Hand URDFs have a `{side}_{pad}_pad_link` for every pad.
