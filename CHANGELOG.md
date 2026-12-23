# Changelog

The first two numbers of the SDK version are the newest recording format it reads. What is new in each format is in [docs/FORMAT.md](docs/FORMAT.md), section 9.

## 1.1.0 (2026-12-23)

- Reads recording format 1.1.
- `umi_data.__version__` and `Recording.format_version`. The reader checks the format when it opens a recording.
- `to_numpy.py` and `to_lerobot.py` save both versions with their output.
