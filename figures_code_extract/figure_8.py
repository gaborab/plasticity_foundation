# code extract generating figure 8, found in cells 2, 6 - 9 of LDA.ipynb
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from core import settings, plot_data_processing, io, utils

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


logreg_df = load_filtered_merged("logistic_regression", )
labram_df = load_filtered_merged("class_nomask_10_22")
labram_df["model"] = "labram"

compare_df = pd.concat([logreg_df, labram_df], ignore_index=True)


def participant_scores(df: pd.DataFrame):
    proba = df[[f"p{k}" for k in range(8)]].to_numpy()
    auc = roc_auc_score(df["label"], proba, multi_class="ovr", average=None, labels=range(8))
    bal_acc = balanced_accuracy_score(df["label"], df["pred"])
    auc_format = {f"auc_{k}": a for k, a in enumerate(auc)}

    return pd.Series({"bal_acc": bal_acc, **auc_format, "n_trials": len(df)})


per_subj_scores = compare_df.groupby(["model", "session", "subject"]).apply(participant_scores).reset_index()

session_colors = {"baseline": "skyblue", "postpatch": "salmon"}

auc_cols = [f"auc_{k}" for k in range(8)]
fig, axd = plt.subplot_mosaic([["A", "B"],
                               ["C", "C"]], figsize=(10, 9), layout="constrained",
                              gridspec_kw={"height_ratios": [1, 0.8]})

per_subj_scores["macro_auc"] = per_subj_scores[auc_cols].mean(axis=1)
wide = per_subj_scores.pivot_table(index=["session", "subject"], columns="model")


for key, metric, chance, title in (("A", "bal_acc", 1 / 8, "Balanced accuracy"),
                                   ("B", "macro_auc", 0.5, "Macro one-vs-rest AUC")):
    ax = axd[key]
    for session, color in session_colors.items():
        d = wide.loc[session, metric]
        ax.scatter(d["logistic_regression"], d["labram"], s=22, alpha=0.75, color=color, label=session)
    lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
    hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], color="gray", linewidth=0.8)
    ax.axhline(chance, color="gray", linestyle=":", linewidth=0.8)
    ax.axvline(chance, color="gray", linestyle=":", linewidth=0.8)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("logistic regression")
    ax.set_ylabel("LaBraM")
    ax.set_title(title)
axd["A"].legend(loc="upper left", ).get_frame().set_edgecolor("black")

ax = axd["C"]
base = per_subj_scores[per_subj_scores["session"] == "baseline"]
x, width = np.arange(8), 0.38
for offset, (model, label, color) in zip((-width / 2, width / 2), (("labram", "LaBraM", "red"), ("logistic_regression", "logistic regression", "purple"))):
    per_class = base[base["model"] == model][auc_cols]
    ax.bar(x + offset, per_class.mean(), width, yerr=per_class.sem(), capsize=2, label=label, color=color)
ax.axhline(0.5, color="gray", linestyle=":", linewidth=0.8)
class_labels = {info["class_id"]: info["label"] for info in settings.LOCATION_CLASSES.values()}
ax.set_xticks(x, [class_labels[k] for k in range(8)])
ax.set_ylim(0.45, None)
ax.set_ylabel("one-vs-rest AUC")
ax.set_title("Per-location AUC, baseline")
ax.legend(loc="upper left", ).get_frame().set_edgecolor("black")

for key, ax in axd.items():
    ax.text(-0.12, 1.05, key, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

plt.show()
