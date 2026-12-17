# Upstream OCHRE compatibility

This fork (`dsafronov1/OCHRE`) carries PCM / external-PCM water heater work on top of
upstream OCHRE (`NatLabRockies/OCHRE`). This file records **which upstream version the
branch code is built against**. Update it every time upstream is merged in.

## Current baseline

| Item | Value |
|---|---|
| Branch | `external-pcm-heatexchanger` |
| Upstream remote / branch | `upstream` → `https://github.com/NatLabRockies/OCHRE.git`, `dev` |
| Upstream commit | `92a78e4` "Flatroof garage (#229)", 2026-06-04 |
| `git describe` of upstream commit | `v0.9.2-116-g92a78e4` |
| `ochre.__version__` | `0.9.2` (upstream has not bumped it yet, so this alone **does not** identify the code) |
| Python | `>=3.11` (upstream now uses `uv` + `uv.lock`) |
| Merged on | 2026-12-17 |

**Compatible with:** OCHRE `dev` at `92a78e4` (v0.9.2 + 116 commits). It is **not** compatible
with the v0.9.2 PyPI release or older. The output API changed (see below).

> The version string is still `0.9.2`, the same as the PyPI release, so cite the upstream
> commit hash (`git describe` output) in any report, not just "OCHRE 0.9.2".

## Upstream changes in this sync that matter for branch code

- **Output registry / `add_output()`**: results are no longer gated with
  `if self.verbosity >= N: results[...] = ...`. Use
  `self.add_output(results, "<name>", value_or_lambda)` and register every new output
  name with a verbosity level in `ochre/defaults/output_registry.py`. An output that is
  not registered is **silently dropped**.
  - Already ported: `Models/Water.py` (`Hot Water Delivered Temperature (C)`,
    `Total Water Output Delivered (L/min)`, `Total Water Output Delivered Temperature (C)`).
  - Still on the old pattern (works, but ignores the registry): `Models/WaterPCM.py`
    PCM outputs and `Models/StateSpaceModel.py` state outputs.
- **ResStock output format** (`output_format="resstock"`) and the golden test suite
  (`test/resstock_golden`) were added.
- **HPWH**: `hp_cop` / `hp_capacity` are now initialized next to `hp_capacity_nominal`
  (fix for the COP being defined too late).
- **Unit conversions** must be listed explicitly. An unknown unit pair now raises.
- Flat garage roof boundary added.

## Known test status at this baseline

- 65 tests fail on **clean upstream `dev` at `92a78e4`** too, mostly
  `test/test_dwelling/test_resstock_golden.py`, so they are not caused by this branch.
- `test/test_models/test_water.py::StratifiedWaterModelTestCase::test_update_water_draw`
  fails because of branch commit `4378f5b` (tank vs. mixing-valve draw flows). The
  expected `h_delivered` for tempered draws needs updating, or the change needs revisiting.
- Environment note: `numpy ~= 1.26` with an unpinned `pyarrow` installs a pyarrow that
  needs NumPy 2. Use `uv sync` (lock file) or pin `pyarrow<20`.

## How to sync with upstream next time

```bash
git fetch upstream
git describe --tags upstream/dev          # record this below
git merge upstream/dev
# resolve conflicts, run tests, compare failures against a clean upstream/dev checkout
```

Then update the **Current baseline** table and add a row to the history.

## Sync history

| Date | Upstream ref | `git describe` | Notes |
|---|---|---|---|
| 2026-12-17 | `dev` @ `92a78e4` | `v0.9.2-116-g92a78e4` | First recorded sync. Output-registry migration for Water.py. |
