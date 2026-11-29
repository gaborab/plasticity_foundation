# code extract generating figure 10, found in cells 2 - 7 of plasticity_tensor_analysis.ipynb (A), cells 2 - 8, 12, 18, 20 of max_t_permutation.ipynb (B), cells 2, 6, 16 - 22 of LDA.ipynb and cell 10 of decoding_injections.ipynb (C)
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.getcwd())

import h5py
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from core import settings, utils, io, plotting
from core import plot_data_processing as data_processor
from core.decoding import metrics as decoding_metrics
from core.permutation_test import max_t_sign_flip_test

model_name = "masking_10_19_2"
subjects = None
conditions = ["global"]
id_low, id_high = None, None
trial_ids = [i for i in range(id_low, id_high)] if id_low is not None and id_high is not None else None
bands = None
exclude_left_patched = True
exclude_right_patched_lefties = True
exclude_button_press = False
time_window = "analysis"

if bands is None:
    bands = list(settings.FREQ_BANDS.keys())
else:
    loaded = []
    for band in bands:
        for key in settings.FREQ_BANDS.keys():
            if band in key:
                loaded.append(key)
    bands = loaded

exclude_subjects = list(settings.EXCLUDED_SUBJECTS)
if exclude_left_patched:
    exclude_subjects.extend(utils.get_subjects_by_eye_dominance("left", settings.DATA_ROOT / "eye_dominance.csv"))
if exclude_right_patched_lefties:
    exclude_subjects.extend(utils.get_subjects_by_eye_dominance("left", settings.DATA_ROOT / "rightpatch_eye_dominance.csv"))
if exclude_button_press:
    press_subjects = [subj for subj in io.get_stored_subject_names(settings.DATA_ROOT) if
                      utils.subject_paradigm(subj, settings.NO_PRESS_FROM_SUBJECT) == "press"]
    exclude_subjects.extend(press_subjects)

TS_METRICS = list(data_processor.TIME_SERIES_METRICS)


def cache_time_series_metrics(reconstruction_path, ts_path):
    tmp_path = ts_path.with_suffix(".tmp")
    with h5py.File(tmp_path, "w") as h5file:
        for patch in settings.PATCH_WINDOWS:
            for trial in io.load_inference_trials(reconstruction_path, stim_patch=patch):
                metric_results = data_processor.calc_time_series_metrics(trial, TS_METRICS, settings.FREQ_BAND_INDICES)
                io.save_time_series_metrics_hdf(subject=trial.subject, condition=trial.condition, idx=trial.idx, patch=patch, h5file=h5file, time_series_metrics=metric_results)
    tmp_path.replace(ts_path)


baseline_merged = []
postpatch_merged = []

for i in range(1, 7):
    fold_path = settings.INFERENCE_DIR / model_name / str(i)
    b_file_path = fold_path / "baseline_reconstruction.h5"
    b_ts_path = fold_path / "baseline_ts_metrics.h5"
    p_file_path = fold_path / "postpatch_reconstruction.h5"
    p_ts_path = fold_path / "postpatch_ts_metrics.h5"

    for reconstruction_path, ts_path in ((b_file_path, b_ts_path), (p_file_path, p_ts_path)):
        if reconstruction_path.exists() and not ts_path.exists():
            cache_time_series_metrics(reconstruction_path, ts_path)

    b_trials = io.load_inference_trials(b_file_path, subjects=subjects, conditions=conditions, idxs=trial_ids, exclude_subjects=exclude_subjects, window=time_window, time_series_path=b_ts_path)

    p_trials = io.load_inference_trials(p_file_path, subjects=subjects, conditions=conditions, idxs=trial_ids, exclude_subjects=exclude_subjects, window=time_window, time_series_path=p_ts_path)

    baseline_merged.extend(b_trials)
    postpatch_merged.extend(p_trials)

ts_channels = None
metric_labels = {"signed_error": "Signed error (output - target) [dB]", "mae": "MAE [dB]", "target": "Target magnitude [dB]", "recon": "Reconstructed magnitude [dB]"}

short_names = [name.split(' ')[-1].split('-')[0] for name in settings.CHORDER_STANDARD]
ts_channel_idxs = [short_names.index(ch) for ch in ts_channels] if ts_channels is not None else None

times_ms = (settings.PATCH_WINDOWS["post"][0] + np.arange(settings.SPECTRAL_TIME_BINS) / settings.TARGET_FS) * 1000
window_ms = [t * 1000 for t in settings.METRIC_WINDOWS[time_window]["post"]]

window_bins = slice(*[round((t - settings.PATCH_WINDOWS["post"][0]) * settings.TARGET_FS)
                      for t in settings.METRIC_WINDOWS[time_window]["post"]])

times_ms = times_ms[window_bins]
times_ms += 1000 / settings.TARGET_FS / 2

channel_text = ", ".join(ts_channels) if ts_channels is not None else "all channels"

grid_metrics = ["target"]
grid_bands = [data_processor.ALL_BANDS, *bands]

for grid_metric in grid_metrics:
    grid_means, grid_sems = {}, {}
    for band in grid_bands:
        b_mean, b_sem, b_n = data_processor.get_subjectwise_time_series_mean(baseline_merged, grid_metric, band, ts_channel_idxs)
        p_mean, p_sem, p_n = data_processor.get_subjectwise_time_series_mean(postpatch_merged, grid_metric, band, ts_channel_idxs)
        grid_means[band] = {"baseline": b_mean[window_bins], "post-patching": p_mean[window_bins]}
        grid_sems[band] = {"baseline": b_sem[window_bins], "post-patching": p_sem[window_bins]}

    fig, axes = plotting.plot_time_series_grid(times_ms, grid_means, sems=grid_sems, y_label=metric_labels[grid_metric],
                                               suptitle=f"{grid_metric}, {channel_text} (subjects: {b_n} baseline, {p_n} post-patching)",
                                               vlines=sorted({0.0, *window_ms}), xlim=window_ms)

metrics = {"signed_error": None}
n_permutations = 10000
alpha = 0.05
seed = 0
min_subjects = 10

band_keys = [*bands, data_processor.ALL_BANDS]

CONTRAST_PATCHES = {"stimulus_locked": ("pre", "post"), "post": ("post",), "pre": ("pre",)}
CONTRAST_LABELS = {"stimulus_locked": "stimulus-locked: (post - pre stimulus) post-patching - baseline",
                   "post": "post-stimulus patch: post-patching - baseline",
                   "pre": "pre-stimulus patch: post-patching - baseline"}
CH_NAMES = [name.replace("EEG ", "").replace("-REF", "") for name in settings.CHORDER_STANDARD]


def paired_rows(session_means, subjects):
    session_subjects, means, counts = session_means
    rows = [session_subjects.index(subject) for subject in subjects]
    return means[rows], counts[rows]


def contrast_diff(means_by_key, subjects):
    values, counts = {}, []
    for session in ("baseline", "postpatch"):
        rows = {patch: paired_rows(means_by_key[(session, patch)], subjects) for patch in patches}
        counts.extend(patch_counts for _, patch_counts in rows.values())
        values[session] = rows["post"][0] - rows["pre"][0] if len(patches) == 2 else rows[patches[0]][0]
    return values["postpatch"] - values["baseline"], counts


info = data_processor.create_topomap_info()
mask_params = dict(marker="o", markerfacecolor="white", markeredgecolor="black", linewidth=0, markersize=7)

for contrast in ("stimulus_locked", "pre"):
    patches = CONTRAST_PATCHES[contrast]
    contrast_label = CONTRAST_LABELS[contrast]

    fold_dirs = sorted((d for d in (settings.INFERENCE_DIR / model_name).iterdir() if d.name.isdigit()), key=lambda d: int(d.name))
    trials = {(session, patch): [] for session in ("baseline", "postpatch") for patch in patches}
    for fold_dir in fold_dirs:
        for (session, patch), session_trials in trials.items():
            session_trials.extend(io.load_inference_trials(fold_dir / f"{session}_reconstruction.h5", conditions=conditions,
                                                           exclude_subjects=exclude_subjects, window=time_window, stim_patch=patch))

    log_means = {metric: {key: data_processor.calc_subject_channel_band_means(key_trials, metric, bands, log=log)
                          for key, key_trials in trials.items()}
                 for metric, log in metrics.items()}

    first_metric = log_means[next(iter(metrics))]
    b_subjects = set.intersection(*(set(first_metric[("baseline", patch)][0]) for patch in patches))
    p_subjects = set.intersection(*(set(first_metric[("postpatch", patch)][0]) for patch in patches))
    subjects = sorted(b_subjects & p_subjects)

    diffs_by_metric = {}
    for metric, means_by_key in log_means.items():
        diffs_by_metric[metric], _ = contrast_diff(means_by_key, subjects)
    diffs = np.concatenate([d.reshape(len(subjects), -1) for d in diffs_by_metric.values()], axis=1)
    cells = pd.MultiIndex.from_product([list(metrics), CH_NAMES, band_keys], names=["metric", "channel", "band"])

    result = max_t_sign_flip_test(diffs, n_permutations=n_permutations, seed=seed, min_subjects=min_subjects)
    logged = np.array([metrics[metric] is not None for metric in cells.get_level_values("metric")])
    results = pd.DataFrame({
        "n": result.n,
        "mean_diff": result.mean,
        "change": np.where(logged, 100 * np.expm1(result.mean), result.mean),
        "change_unit": np.where(logged, "%", "dB"),
        "d_z": result.t / np.sqrt(result.n),
        "t": result.t,
        "p_single_step": result.p_single_step,
        "p_step_down": result.p_step_down,
    }, index=cells)
    results["significant"] = results["p_step_down"] <= alpha

    t_limit = np.nanmax(np.abs(results["t"]))

    for metric in metrics:
        metric_results = results.loc[metric]
        tested = metric_results[metric_results["t"].notna()]
        unit = "%" if metrics[metric] is not None else "dB"
        rows = [("change", f"change ({unit})", np.nanmax(np.abs(tested["change"]))), ("t", "t", t_limit)]

        fig, axes = plt.subplots(len(rows), len(band_keys), figsize=(4 * len(band_keys), 7.5))
        for col, band in enumerate(band_keys):
            band_results = metric_results.xs(band, level="band").loc[CH_NAMES]
            keep = np.flatnonzero(band_results["t"].notna())
            images = []
            for row, (column, _, limit) in enumerate(rows):
                im, _ = mne.viz.plot_topomap(band_results[column].to_numpy(dtype=float)[keep], mne.pick_info(info, keep), axes=axes[row, col],
                                             show=False, vlim=(-limit, limit), cmap="RdBu_r",
                                             mask=band_results["significant"].to_numpy(dtype=bool)[keep], mask_params=mask_params)
                images.append(im)
            axes[0, col].set_title(band)
        for row, (_, label, _) in enumerate(rows):
            fig.colorbar(images[row], ax=axes[row], shrink=0.8, label=label)
        fig.suptitle(f"{metric}, {contrast_label} (N={len(subjects)} subjects), stimulus type: {', '.join(conditions) if conditions else 'all'}", y=1.0)
        plt.show()

subjects = None
conditions = None
trial_ids = None

sliding_name = "sliding_lda"
n_permutations = 5000


def load_time_metrics(name, file_suffix="reconstruction"):
    run_dir = settings.INFERENCE_DIR / name
    folds = sorted(int(d.name) for d in run_dir.iterdir() if d.is_dir() and d.name.isdigit())
    frames = []
    for session in ("baseline", "postpatch"):
        trials = []
        for k in folds:
            path = run_dir / str(k) / f"{session}_{file_suffix}.h5"
            with h5py.File(path, "r") as f:
                set_names, times = [str(s) for s in f.attrs["sets"]], np.asarray(f.attrs["times"])
            trials.extend(io.load_inference_trials(path, subjects=subjects, conditions=conditions, idxs=trial_ids,
                                                   exclude_subjects=exclude_subjects, stim_patch=None))
        frames.append(decoding_metrics.time_metrics_frame(trials, name, session, set_names, times, settings.N_LOCATION_CLASSES))
    return pd.concat(frames, ignore_index=True), set_names, times


time_df, set_names, times = load_time_metrics(sliding_name)
primary_set = set_names[0]

auc_df = time_df[(time_df["metric"] == "auc") & (time_df["set"] == primary_set)]

if settings.Q4_ACCURACY_WINDOW is None:
    grand = auc_df[auc_df["session"] == "baseline"].groupby(["subject", "time"])["value"].mean().unstack("time")
    found = [c for c in decoding_metrics.cluster_test_vs_chance(grand.to_numpy(), 0.5, n_permutations, settings.SEED) if c[2] < 0.05]
    if not found:
        raise ValueError("No baseline cluster above chance, the accuracy window can't be chosen")
    first, last, p = max(found, key=lambda c: c[1] - c[0])
    accuracy_window = (round(float(grand.columns[first]), 3), round(float(grand.columns[last]), 3))
else:
    accuracy_window = settings.Q4_ACCURACY_WINDOW


def q4_contrasts(time_df, accuracy_window, set_name):
    auc_df = time_df[(time_df["metric"] == "auc") & (time_df["set"] == set_name)]

    def class_curves(session):
        table = auc_df[auc_df["session"] == session].pivot_table(index=["subject", "class"], columns="time", values="value")
        return {s: table.loc[s].reindex(range(settings.N_LOCATION_CLASSES)).to_numpy() for s in table.index.get_level_values(0).unique()}

    baseline_curves, postpatch_curves = class_curves("baseline"), class_curves("postpatch")
    both = sorted(set(baseline_curves) & set(postpatch_curves))
    baseline_slots, q4_subjects = decoding_metrics.side_slots(np.stack([baseline_curves[s] for s in both]), both, eyes, settings.LOCATION_CLASSES)
    postpatch_slots, _ = decoding_metrics.side_slots(np.stack([postpatch_curves[s] for s in both]), both, eyes, settings.LOCATION_CLASSES)
    curve_times = np.asarray(auc_df["time"].drop_duplicates().sort_values())

    in_window = (curve_times >= accuracy_window[0] - 1e-9) & (curve_times <= accuracy_window[1] + 1e-9)
    accuracy = decoding_metrics.accuracy_contrasts(baseline_slots[..., in_window].mean(-1), postpatch_slots[..., in_window].mean(-1))
    smoothing = round(settings.Q4_LATENCY_SMOOTHING / (curve_times[1] - curve_times[0]))
    latency = decoding_metrics.latency_contrasts(curve_times, decoding_metrics.smooth(baseline_slots, smoothing),
                                                 decoding_metrics.smooth(postpatch_slots, smoothing), 0.5,
                                                 settings.Q4_AREA_FRACTION, settings.Q4_LATENCY_SEARCH, settings.Q4_AREA_FLOOR)
    q4 = pd.concat([accuracy, latency], ignore_index=True)
    for kind in ("change", "baseline only"):
        q4.loc[q4["kind"] == kind, "p_holm"] = decoding_metrics.holm(q4.loc[q4["kind"] == kind, "p"])
    return q4, q4_subjects


eyes = decoding_metrics.patched_eyes(settings.DATA_ROOT / "eye_dominance.csv", settings.DATA_ROOT / "rightpatch_eye_dominance.csv")
q4, q4_subjects = q4_contrasts(time_df, accuracy_window, primary_set)

injection_prefix = "lda_injection"
split_seeds = [0, 1, 2]
null_split_seeds = [0, 1, 2]


def side_subject_values(time_df, set_name):
    auc_df = time_df[(time_df["metric"] == "auc") & (time_df["set"] == set_name)]
    tables = {session: auc_df[auc_df["session"] == session].pivot_table(index=["subject", "class"], columns="time", values="value")
              for session in ("baseline", "postpatch")}
    both = sorted(set(tables["baseline"].index.get_level_values(0)) & set(tables["postpatch"].index.get_level_values(0)))
    slots = {}
    for session, table in tables.items():
        class_values = np.stack([table.loc[s].reindex(range(settings.N_LOCATION_CLASSES)).to_numpy() for s in both])
        slots[session], subjects_q4 = decoding_metrics.side_slots(class_values, both, eyes, settings.LOCATION_CLASSES)
    curve_times = np.asarray(auc_df["time"].drop_duplicates().sort_values())

    in_window = (curve_times >= accuracy_window[0] - 1e-9) & (curve_times <= accuracy_window[1] + 1e-9)
    accuracy_change = slots["postpatch"][..., in_window].mean(-1) - slots["baseline"][..., in_window].mean(-1)

    smoothing = round(settings.Q4_LATENCY_SMOOTHING / (curve_times[1] - curve_times[0]))
    data = np.stack([decoding_metrics.smooth(slots[s], smoothing) for s in ("baseline", "postpatch")], axis=1)

    def latency_change(mean_curves):
        latencies = [[decoding_metrics.fractional_area_latency(curve_times, curve, 0.5, settings.Q4_AREA_FRACTION, settings.Q4_LATENCY_SEARCH, settings.Q4_AREA_FLOOR)
                      for curve in session_curves] for session_curves in mean_curves]
        return np.array(latencies[1]) - np.array(latencies[0])

    n = len(data)
    full = latency_change(data.mean(axis=0))
    pseudo = np.stack([n * full - (n - 1) * latency_change(np.delete(data, i, axis=0).mean(axis=0)) for i in range(n)])

    rows = []
    for name, ecc in decoding_metrics.Q4_CONTRASTS:
        if name != "patched - other":
            continue
        accuracy = decoding_metrics.contrast(accuracy_change, name, ecc)
        for measure, values, estimate in (("accuracy", accuracy, np.nanmean(accuracy)),
                                          ("latency", decoding_metrics.contrast(pseudo, name, ecc), decoding_metrics.contrast(full, name, ecc))):
            rows += [{"subject": s, "measure": measure, "ecc": ecc, "value": v, "estimate": estimate} for s, v in zip(subjects_q4, values)]
    return pd.DataFrame(rows)


def planted_side_sign(condition, subjects_q4):
    info = settings.LOCATION_CLASSES[condition]
    patched = {eyes[s] for s in subjects_q4}
    return (1 if info["side"] in patched else -1) if len(patched) == 1 and info["side"] != "T" else np.nan


null_subjects, planted_subjects = [], []
for null_seed in null_split_seeds:
    injection_df, injection_sets, _ = load_time_metrics(f"{injection_prefix}_null_split{null_seed}")
    null_subjects.append(side_subject_values(injection_df, injection_sets[0]).assign(seed=null_seed))
null_subjects = pd.concat(null_subjects, ignore_index=True)

for split_seed in split_seeds:
    split_suffix = f"_split{split_seed}"
    for plant_type in ("delay",):
        plant_prefix = f"{injection_prefix}_{plant_type}_"
        for run_dir in sorted(settings.INFERENCE_DIR.glob(f"{plant_prefix}*{split_suffix}")):
            condition, size = run_dir.name[len(plant_prefix):-len(split_suffix)].rsplit("_", 1)
            size = int(size.removesuffix("ms")) / 1000
            label = settings.LOCATION_CLASSES[condition]["label"]
            injection_df, injection_sets, _ = load_time_metrics(run_dir.name)
            _, subjects_q4 = q4_contrasts(injection_df, accuracy_window, injection_sets[0])
            subject_values = side_subject_values(injection_df, injection_sets[0])
            planted_rows = subject_values[(subject_values["measure"] == "latency") & (subject_values["ecc"] == settings.LOCATION_CLASSES[condition]["ecc"])]
            planted_subjects.append(planted_rows.assign(seed=split_seed, type=plant_type, **{"class": label}, size=size,
                                                        sign=planted_side_sign(condition, subjects_q4)))
planted_subjects = pd.concat(planted_subjects, ignore_index=True)

marked_delays = [0.02, 0.04]
show_baseline = True

kinds = {"change": "change (post-patching - baseline)", "baseline only": "baseline asymmetry"}
if not show_baseline:
    kinds.pop("baseline only")
latency = q4[(q4["contrast"] == "patched - other") & (q4["measure"] == "latency") & (q4["ecc"] == "near")].set_index("kind")

null_near = null_subjects[(null_subjects["measure"] == "latency") & (null_subjects["ecc"] == "near")].dropna(subset=["value"])
injection_seeds = sorted(null_near["seed"].unique())
centred = null_near["value"] - null_near.groupby("seed")["value"].transform("mean")
null_se = np.sqrt((centred ** 2).sum() / (len(null_near) - len(injection_seeds))) / np.sqrt(null_near["subject"].nunique())
null_estimates = null_near.drop_duplicates("seed").set_index("seed")["estimate"]

delays = planted_subjects[(planted_subjects["type"] == "delay") & (planted_subjects["measure"] == "latency") & (planted_subjects["ecc"] == "near")]
delays = delays.drop_duplicates(["class", "size", "seed"]).copy()
delays["recovered"] = (delays["estimate"] - delays["seed"].map(null_estimates)) * delays["sign"]
recovered_by_side = delays.groupby(["size", "class"])["recovered"].mean()

fig, ax = plt.subplots(figsize=(8, 1.6 + 0.7 * len(kinds)), layout="constrained")
for y, (kind, label) in enumerate(kinds.items()):
    row = latency.loc[kind]
    half_width = 1.96 * row["se"]
    ax.errorbar(row["estimate"] * 1000, y, xerr=half_width * 1000, fmt="o", capsize=4, color="black" if kind == "change" else "gray")
ax.axvline(0, color="gray", linewidth=0.8)
ax.axvspan(-1.96 * null_se * 1000, 1.96 * null_se * 1000, color="gray", alpha=0.2, linewidth=0,
           label=f"null ± 1.96 SE (injection test, split seeds {', '.join(map(str, injection_seeds))})")
recovered_marks = []
for i, planted in enumerate(marked_delays):
    by_side = recovered_by_side[np.isclose(recovered_by_side.index.get_level_values("size"), planted)] * 1000
    recovered = by_side.mean()
    recovered_marks.append(recovered)
    ax.axvline(recovered, color="tab:blue", linestyle=":", alpha=0.7,
               label="recovered planted delay (injection test)" if i == 0 else None)
    ax.text(recovered, 1.02, f"{planted * 1000:g} ms planted:\n{recovered:.0f} ms recovered",
            transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8, color="tab:blue")
ax.set_yticks(range(len(kinds)), list(kinds.values()))
ax.set_ylim(len(kinds) - 0.5, -0.5)
ax.set_xlim(right=max(ax.get_xlim()[1], max(recovered_marks) + 10))
ax.set_xlabel("relative latency change of the patched side (ms)")
ax.legend(loc="lower right", fontsize=8).get_frame().set_edgecolor("black")
plt.show()
