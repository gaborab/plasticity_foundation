# code extract generating figure 7, found in cells 2 - 18 of decoding_injections.ipynb
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.getcwd())

import random

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from core import settings, plot_data_processing, io, utils
from core.decoding import metrics as decoding_metrics

subjects = None
conditions = None
id_low, id_high = None, None
trial_ids = [i for i in range(id_low, id_high)] if id_low is not None and id_high is not None else None
exclude_left_patched = True
exclude_right_patched_lefties = True
exclude_button_press = False

exclude_subjects = list(settings.EXCLUDED_SUBJECTS)
if exclude_left_patched:
    exclude_subjects.extend(utils.get_subjects_by_eye_dominance("left", settings.DATA_ROOT / "eye_dominance.csv"))
if exclude_right_patched_lefties:
    exclude_subjects.extend(utils.get_subjects_by_eye_dominance("left", settings.DATA_ROOT / "rightpatch_eye_dominance.csv"))
if exclude_button_press:
    press_subjects = [subj for subj in io.get_stored_subject_names(settings.DATA_ROOT) if utils.subject_paradigm(subj, settings.NO_PRESS_FROM_SUBJECT) == "press"]
    exclude_subjects.extend(press_subjects)

CH_NAMES = [name.replace("EEG ", "").replace("-REF", "") for name in settings.CHORDER_STANDARD]


def load_filtered_merged(model_name, mode="trial", ch_names=CH_NAMES, sessions=("baseline", "postpatch")):
    run_dir = settings.INFERENCE_DIR / model_name
    folds = sorted(int(d.name) for d in run_dir.iterdir() if d.is_dir() and d.name.isdigit())
    frames = []
    for session in sessions:
        merged = []
        for i in folds:
            file_path = settings.INFERENCE_DIR / model_name / str(i) / f"{session}_reconstruction.h5"
            merged.extend(io.load_inference_trials(file_path, subjects=subjects, conditions=conditions, idxs=trial_ids, exclude_subjects=exclude_subjects, window="full", stim_patch=None))
        if mode == "channel":
            frames.append(plot_data_processing.class_channels_frame(merged, model_name, session=session, ch_names=ch_names))
        else:
            frames.append(plot_data_processing.class_trials_frame(merged, model_name, session=session))
    return pd.concat(frames, ignore_index=True)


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
    for plant_type in ("delay", "classattenuation"):
        plant_prefix = f"{injection_prefix}_{plant_type}_"
        for run_dir in sorted(settings.INFERENCE_DIR.glob(f"{plant_prefix}*{split_suffix}")):
            condition, size = run_dir.name[len(plant_prefix):-len(split_suffix)].rsplit("_", 1)
            size = int(size.removesuffix("ms")) / 1000 if plant_type == "delay" else float(size)
            label = settings.LOCATION_CLASSES[condition]["label"]
            injection_df, injection_sets, _ = load_time_metrics(run_dir.name)
            _, subjects_q4 = q4_contrasts(injection_df, accuracy_window, injection_sets[0])
            subject_values = side_subject_values(injection_df, injection_sets[0])
            measure = "latency" if plant_type == "delay" else "accuracy"
            planted_rows = subject_values[(subject_values["measure"] == measure) & (subject_values["ecc"] == settings.LOCATION_CLASSES[condition]["ecc"])]
            planted_subjects.append(planted_rows.assign(seed=split_seed, type=plant_type, **{"class": label}, size=size,
                                                        sign=planted_side_sign(condition, subjects_q4) * (1 if plant_type == "delay" else -1)))
planted_subjects = pd.concat(planted_subjects, ignore_index=True)

labram_injection_model = "class_10_22"
labram_split_seeds = [0, 1, 2]


def split_half_b(df, seed):
    rng = random.Random(seed)
    half_b = set()
    for (subject, condition), group in df[["subject", "condition", "id"]].drop_duplicates().groupby(["subject", "condition"], sort=True):
        ids = sorted(group["id"])
        rng.shuffle(ids)
        half_b |= {(subject, condition, idx) for idx in ids[len(ids) // 2:]}
    return pd.MultiIndex.from_frame(df[["subject", "condition", "id"]]).isin(list(half_b))


recovery_attenuations = [0.1, 0.25, 0.5, 1]
recovery_split_seeds = labram_split_seeds


def pooled_mean_se(per_seed):
    values = pd.concat(dict(enumerate(per_seed)), names=["seed", "subject"]).dropna()
    centred = values - values.groupby(level="seed").transform("mean")
    n_seeds, n_subjects = values.index.get_level_values("seed").nunique(), values.index.get_level_values("subject").nunique()
    return {"drop": values.mean(), "se": np.sqrt((centred ** 2).sum() / (len(values) - n_seeds)) / np.sqrt(n_subjects), "n": n_subjects}


auc_injection_runs = {"right_2": f"{labram_injection_model}_inj_{{a:g}}",
                      "left_2": f"{labram_injection_model}_inj_left_2_{{a:g}}"}


def subject_class_auc(trials, class_id):
    proba = [f"p{k}" for k in range(settings.N_LOCATION_CLASSES)]
    return pd.Series({subject: decoding_metrics.ovr_auc(rows["label"].to_numpy(), rows[proba].to_numpy(), settings.N_LOCATION_CLASSES)[class_id]
                      for subject, rows in trials.groupby("subject")})


uninjected_trials = load_filtered_merged(labram_injection_model, sessions=("baseline",))
uninjected_half_b = {seed: split_half_b(uninjected_trials, seed) for seed in recovery_split_seeds}
split_rows, labram_auc_null = [], {}
for condition, run_name in auc_injection_runs.items():
    class_id, label = settings.CONDITION_CLASS_IDS[condition], settings.LOCATION_CLASSES[condition]["label"]
    half_a_auc = {seed: subject_class_auc(uninjected_trials[~half], class_id) for seed, half in uninjected_half_b.items()}
    labram_auc_null[label] = pooled_mean_se([half_a_auc[seed] - subject_class_auc(uninjected_trials[half], class_id)
                                             for seed, half in uninjected_half_b.items()])
    for attenuation in recovery_attenuations:
        run = run_name.format(a=attenuation)
        if not (settings.INFERENCE_DIR / run).exists():
            continue
        injected_trials = load_filtered_merged(run, sessions=("postpatch",))
        split_rows.append({"class": label, "a": attenuation,
                           **pooled_mean_se([half_a_auc[seed] - subject_class_auc(injected_trials[split_half_b(injected_trials, seed)], class_id)
                                             for seed in recovery_split_seeds])})
labram_auc_split = pd.DataFrame(split_rows)

planted_subjects = planted_subjects.merge(null_subjects, on=["seed", "subject", "measure", "ecc"], suffixes=("", "_null"))
planted_subjects["recovered"] = (planted_subjects["estimate"] - planted_subjects["estimate_null"]) * planted_subjects["sign"]


def single_split_se(rows, column):
    rows = rows.dropna(subset=[column])
    centred = rows[column] - rows.groupby("seed")[column].transform("mean")
    pooled_sd = np.sqrt((centred ** 2).sum() / (len(rows) - rows["seed"].nunique()))
    return pooled_sd / np.sqrt(rows["subject"].nunique())


side = (planted_subjects.groupby(["type", "class", "size", "measure", "ecc"])
        .apply(lambda rows: pd.Series({"recovered": rows["recovered"].mean(), "se": single_split_se(rows, "value"),
                                       "n": rows["subject"].nunique(), "seeds": rows["seed"].nunique()}))
        .reset_index())


def null_band(ax, rows, scale=1.0):
    (measure, ecc), = rows[["measure", "ecc"]].drop_duplicates().itertuples(index=False)
    null_rows = null_subjects[(null_subjects["measure"] == measure) & (null_subjects["ecc"] == ecc)]
    se = single_split_se(null_rows, "value") * scale
    ax.axhspan(-1.96 * se, 1.96 * se, color="gray", alpha=0.2, linewidth=0, label="null ± 1.96 SE")


attenuation = side[side["type"] == "classattenuation"]
delay = side[(side["type"] == "delay") & (side["ecc"] == "near")]
colors = {label: f"C{i}" for i, label in enumerate(sorted(attenuation["class"].unique()))}

fig, axd = plt.subplot_mosaic([["A", "A", "B", "B"], [".", "C", "C", "."]], figsize=(10, 9), layout="constrained")

ax = axd["A"]
null_band(ax, attenuation)
for label, rows in attenuation.groupby("class"):
    ax.errorbar(rows["size"], rows["recovered"], yerr=1.96 * rows["se"], marker="o", capsize=3, color=colors[label], label=label)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xticks(np.sort(attenuation["size"].unique()))
ax.set_xlabel("planted attenuation a")
ax.set_ylabel("recovered AUC drop")
ax.legend(loc="upper left").get_frame().set_edgecolor("black")

ax = axd["B"]
for i, (label, rows) in enumerate(labram_auc_split.groupby("class")):
    null_auc = labram_auc_null[label]
    low, high = null_auc["drop"] + np.array([-1.96, 1.96]) * null_auc["se"]
    ax.axhspan(low, high, color="gray", alpha=0.2, linewidth=0, label="null ± 1.96 SE" if i == 0 else None)
    ax.errorbar(rows["a"], rows["drop"], yerr=1.96 * rows["se"], marker="o", capsize=3, color=colors.get(label), label=label)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xticks(recovery_attenuations)
ax.set_xlabel("planted attenuation a")
ax.set_ylabel("AUC drop of the planted class")
ax.legend(loc="upper left").get_frame().set_edgecolor("black")

ax = axd["C"]
null_band(ax, delay, scale=1000)
for label, rows in delay.groupby("class"):
    ax.errorbar(rows["size"] * 1000, rows["recovered"] * 1000, yerr=1.96 * rows["se"] * 1000, marker="o", capsize=3, label=label)
sizes = np.sort(delay["size"].unique()) * 1000
ax.plot([0, sizes.max()], [0, sizes.max()], color="gray", linestyle="--", linewidth=0.8, label="recovered = planted")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_xticks(sizes)
ax.set_xlabel("planted delay (ms)")
ax.set_ylabel("recovered delay (ms)")
ax.legend(loc="upper left").get_frame().set_edgecolor("black")

for key, ax in axd.items():
    ax.text(-0.12, 1.05, key, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", gid="panel_label")
plt.show()
