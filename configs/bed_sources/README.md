# BED source records

One YAML per BED candidate dataset: where it lives, which version, which files (by stage), licence and human-data
status. `python -m pfns4neurostim bed_fetch` reads nothing else. Tiers were accepted by the user on 2026-11-25 and set
the **order of download and visualization only** (plan: `.research_assistant/docs/ideas/bed-dataset-screening-views.md`).

- Stages: `metadata` first (readme, manifest, subject sheets), then `primary`. A large dataset gets its `primary` stage
  only after its metadata has been read and the subject subset is chosen.
- Every real fetch needs the user's OK on the dry-run listing (file, source, size), a known licence or `--licence-ok`,
  and a `permission_note` for human data. (The gate rubric was dropped on 2026-11-25: the user selects datasets from this
  metadata.)
- Descriptive metadata for that choice: `axes` (kind metric / categorical, levels, provenance) and `extraction` (access,
  format, effort low / medium / high). Dimensionality category: >= 3 metric axes is high-dimensional (may be a sparse
  grid); 1-2 axes should be dense along each axis.
- SPARC files are read from SPARC's AWS Open Data bucket over HTTPS, file by file: no account, no 10 GB limit.
- Not here on purpose: Zenodo 16746532 (tier D, Python pickles) and Mendeley rmj2kngzbp (tier F, excluded).
- This directory is not a config group: `config.py` never composes it into an experiment.

## Adding a dataset

1. **Record**: `configs/bed_sources/<id>.yaml` (copy the closest existing record; `id` = file stem). Put the licence
   and, for human data, the `permission_note` in it.
2. **Fetch**: `python -m pfns4neurostim bed_fetch --source configs/bed_sources/<id>.yaml --stage metadata --dry-run`;
   show the user the file / source / size listing, then rerun with `--approve <id>`. Files land in
   `data/external/<id>/raw/<stage>/` (`fetch.raw_dir`); deep repository paths are handled by `fetch.long_path`.
3. **Loader**: `src/pfns4neurostim/data/loaders/bed_<id>.py`, one public `load_<id>(data_root, ...) -> BedTrials`
   (see `bed_hbmep_rat.py`). Read from `raw_dir(data_root, <id>, <stage>)`; return `from_arrays(<id>, <cohort>, AXES,
   ...)` with the cohort from `fetch.file_stamp` of the raw file(s) (or a pinned repository version); put every
   declared choice in the module docstring and in `notes`; keep the one function that knows the file format
   isolated, so an unvalidated format is one place to fix.
4. **Registry**: one line in `data/external/registry.py::LOADERS`, named `<id>` (the runner requires the table's
   `source_id` to equal the loader name).
5. **Config**: `configs/experiment/bed_screening_<id>.yaml` (copy one; loader arguments under `loader.args`, never
   `data_root`). Run `python -m pfns4neurostim bed_screening --config <it>`; outputs go to
   `output/bed/bed-screening/<id>[/<condition>]/<tag>/`, `--replot` rebuilds the figures from the tables.
6. **Tests**: `tests/data/test_bed_<id>.py` on a small synthetic file written into a `tmp_path` raw directory (known
   values, the declared choices, each fail-fast error), plus an optional test on the real file that skips when it is
   absent.
