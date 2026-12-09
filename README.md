# Samsung-30T-State-of-Power-Estimation

This repository holds the code behind the manuscript "Online scale adaptation of state of power requests to a target exceedance rate from binary feedback". The study uses three Samsung INR21700-30T cells (NCA) from the RPCWBY dataset and an external cell of the same model from an earlier campaign of that dataset. It covers:

- the five local predictors and the online scale adaptation;
- the scoring of the benchmark, together with the information-flow and leakage audits and the post hoc analyses;
- the comparators, including the offline equivalent circuit comparator and the reproduction of Chen et al. in the setting of the original study;
- the supplementary analyses of the revised manuscript (external cell, drive-cycle demand, alternative online rules, predictors without preceding pulses, metrics and resampling);
- the microcontroller port;
- the scripts that build the tables and figures.

Data and generated results are not included.

## Data

The scripts read the RPCWBY dataset (Borealis, doi:10.5683/SP3/RPCWBY, CC BY 4.0). Put its files in `raw/RPCWBY/` at the repository root:

```
raw/RPCWBY/0_SOP_summary.xlsx
raw/RPCWBY/1_Test_1.zip
raw/RPCWBY/2_Test_2.zip
raw/RPCWBY/3_Test_3.zip
raw/RPCWBY/Arbin Cycler Protocols.zip
```

The reproduction of Chen et al., the offline equivalent circuit comparator, and the drive-cycle demand of the supplementary analyses also read the Samsung INR21700-30T drive-cycle and HPPC data of Kollmeyer (Mendeley Data, doi:10.17632/9xyvy2njj3.2, CC BY 4.0). Put its temperature folders (for example `25degC/`) in `raw/Mendeley/`.

All paths in the code are relative. Each script finds its inputs from its own location, and writes its outputs into the experiment folder next to it.

Some scripts also read intermediate tables from earlier processing steps that are not part of this repository. An example is the benchmark row table `experiments/unseen_cell_sop_20260914/closedloop_v251/src/bench_rows.csv`.

## Layout

| Folder | Contents |
|---|---|
| `analysis/` | Shared loaders and models: raw-data reader, ECM surfaces, EKF, LSTM voltage model, ridge SOH estimator, and the 2RC fits of the HPPC pulses of the Mendeley cell (`mendeley_ecm.py`, with the pulse detection and fit of `uypydj_hppc_resistance.py` and `uypydj_ecm.py`) |
| `experiments/unseen_cell_sop_20260914/` | Study scripts and every module they import |
| `paper_package_lsad_20261013_r3/` | Builds the fact table and the data tables used in the manuscript from the experiment outputs |
| `comparisons/20261014_baseline_pilot/` | Baselines that use the preceding pulse directly |
| `comparisons/20261104_ecm_rls/src/` | Equivalent circuit comparator with online recursive least-squares identification |
| `tables/` | `build_tables.py <repository root> <output dir>` builds Tables 1, 3, 4 and 5 |
| `figures/source/` | Builders of Figs. 1–5 (`build_fig1.py` to `build_fig5.py`) and their checks |
| `supplementary_analyses/` | Analyses added in the revision (see below) |

## Main scripts

These are in `experiments/unseen_cell_sop_20260914/`.

| Script | Role |
|---|---|
| `audit_rpcwby_aging_sop_v84.py`, `feasibility_audit_v106.py`, `diag_v261.py` | Definitions and audits of the reference SOP measurements |
| `closedloop_v251.py` | Requested-power scoring, where an ideal voltage clamp turns an over-request into an intervention |
| `closedloop_v253.py` | Per-row response model and simulation of the ideal voltage clamp |
| `closedloop_v255.py`, `closedloop_v256.py` | Scale calibration without the evaluated cell, over calibration targets of 4–6 % |
| `leakfree_v272.py` | Five local predictors and the leakage audit |
| `strict_v268.py` | Discharge calibration from models trained on the third cell alone |
| `cltrain_v274_features.py`, `specaudit_v287_features.py` | Features from the raw records |
| `specaudit_v287.py` | Local predictors after the specification audit: the manuscript configuration with fixed and adapted scales |
| `adaptive_v284.py` | Online adaptation of the derating scale |
| `compare_v278.py`, `s5_v286_posthoc.py` | Predictor implementation before the audit |
| `invariance_v276.py`, `posthoc_lsad_v320.py`, `posthoc_v321.py` | Information-flow checks and post hoc analyses |
| `selbias_v324.py` | Optimism from choosing among variants, and the resampling range |
| `chen_v265.py`, `chen_v266.py` | Reproduction of the LSTM-plus-search SOP method of Chen et al. |
| `presubmit_v281.py` | Pre-submission checks, including the common-scale check of the Chen reproduction |
| `mcu_port_v322/` | C port, STM32H563 firmware and host scripts for the microcontroller timing and memory measurements |
| `export_ecm_samsung30t_v208.py`, `unified_sop_v207.py`, `table_sop_v208.py` | ECM table of the offline equivalent circuit comparator: export of the fits of `analysis/mendeley_ecm.py` to the tables `ecm_tables_v208/` with a replay against the raw files, and the table SOP check |
| `othercells_v301.py`, `owntrend_v300.py`, `appdomain_v298.py` | Scoring of the cells of other models, used by `supplementary_analyses/other_cell_models/` |
| `chen_repro_v282_build.py`, `chen_repro_v282.py`, `chen_repro_v282_mb.py` | Reproduction of Chen et al. in the setting of the original study: data build, training and evaluation (`_mb` accumulates the batch gradient in micro-batches and was used with 1000 epochs) |

## Supplementary analyses

These are in `supplementary_analyses/`. Scripts whose names start with `server_` and the scripts in `external_cell_S5/`, `other_cell_models/` and `calibration/cal_dump.py` import the modules of `experiments/unseen_cell_sop_20260914/` and read the raw data. The other scripts take a project root as their argument and read the intermediate tables named in their docstrings, which are not part of this repository.

| Folder | Manuscript | Contents |
|---|---|---|
| `external_cell_S5/` | Sections 2.9 and 3.8, Appendix C.8 | Scoring of the external cell S5 and the descriptive check of its main observations |
| `other_cell_models/` | Appendix C.8 | Scoring of the Tesla Panasonic (NCA) and A123 (LFP) cells of the dataset |
| `offline_ecm/` | Sections 2.8 and 3.7, Appendix C.7 | Offline equivalent circuit comparator from the HPPC tables of a new cell, with and without the preceding-pulse correction. The tables are the output of `experiments/unseen_cell_sop_20260914/export_ecm_samsung30t_v208.py` |
| `calibration/` | Section 3.5, Appendix C.14 | Calibration transfer and starting scales without the single-cell model |
| `pulse_free_predictors/` | Sections 3.3 and 3.7, Appendix C.13 | Local predictors refitted without preceding-pulse features, and the adaptation on predictors without pulse inputs |
| `demand_limited_feedback/` | Section 3.4, Appendix C.11, Table C.2 | Replay of the update rules under drive-cycle demand |
| `online_alternatives/` | Section 3.5, Appendix C.12, Table C.3 | Alternative online calibration rules on the benchmark cells and S5 |
| `metrics_statistics/` | Sections 2.2 and 3.1, Appendix C.4, Table C.1 | Exceedance intervals from the bootstrap over characterisation files and the threshold grid |
| `chen_reproduction/` | Appendix C.7 | Rebuilt input stream of the Chen reproduction and the state-of-charge input check |
| `appendix_tables/` | Tables C.2 and C.3 | Builder of the two appendix tables from the outputs above |

## Requirements

- Python 3.12. Install the packages with `pip install -r requirements.txt`.
- To build the firmware in `mcu_port_v322/fw` and `mcu_port_v322/fw_v322b`:
  - the GNU Arm toolchain (`arm-none-eabi-*`) on `PATH`, or the make variable `TOOLCHAIN` set to its `bin` directory;
  - the STM32CubeH5 firmware package unpacked as `mcu_port_v322/STM32Cube_FW_H5_V1.7.0`, or the make variable `FW_ROOT` set to its location.
- To run the board scripts, `STM32_Programmer_CLI` from STM32CubeProgrammer must be on `PATH`.

## License

The code is released under the MIT License (see `LICENSE`). The datasets keep their own licenses (CC BY 4.0).
