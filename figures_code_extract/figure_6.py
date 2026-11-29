# code extract generating figure 6, found in cells 2 - 5, 19 - 21 of injection_channels.ipynb
import os
import sys
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import svgutils.compose as sc

from core import settings
from core import utils as core_utils
from core.plot_data_processing import create_topomap_info

model_name = "masking_10_19_2"
head_model = "fsaverage"
band = f"all bands ({settings.FREQ_WINDOW_LABEL})"
negative_gain, positive_gain, mixed_gain = -0.25, 0.25, 1.0
split_seeds = [0, 1, 2]
n_channels = settings.INJECTION_N_ROI
output_roots = {"LaBraM": settings.BASE_DIR / "outputs" / "labram_injection",
                "ridge": settings.BASE_DIR / "outputs" / "ridge_inj_labram"}


def channel_strength(mixed):
    topographies, relative_gains, _ = core_utils.injected_sources(
        head_model, settings.INJECTION_LABELS, settings.MIXED_INJECTION_GAINS if mixed else None,
        settings.INJECTION_SOURCE_DEPTH, settings.RSFREQ, settings.EGI_TO_1020_MAP, settings.CHORDER_STANDARD)
    G = np.stack(list(topographies.values()), axis=1)
    relative = np.array([relative_gains[name] for name in topographies])
    ch_names = [name.split(' ')[-1].split('-')[0] for name in settings.CHORDER_STANDARD]
    return pd.Series(np.abs(G @ relative), index=ch_names).sort_values(ascending=False)


single_strength = channel_strength(mixed=False)
mixed_strength = channel_strength(mixed=True)


def load_changes(model, injection, version):
    folder = output_roots[model] / model_name / f"{injection}_{head_model}"
    seeds = split_seeds if "{seed}" in version else [0]
    per_channel = pd.concat([pd.read_csv(folder / f"injection{version.format(seed=seed)}.csv").assign(seed=seed) for seed in seeds])
    per_channel = per_channel[(per_channel["band"] == band) & (per_channel["gain"] != 0)]
    return per_channel.set_index(["gain", "subject", "channel", "seed"])[["signal_change", "signed_error_change"]]


def single_split_se(values):
    values = values.dropna()
    centred = values - values.groupby(level="seed").transform("mean")
    n_seeds, n_subjects = values.index.get_level_values("seed").nunique(), values.index.get_level_values("subject").nunique()
    return np.sqrt((centred ** 2).sum() / (len(values) - n_seeds)) / np.sqrt(n_subjects)


def recovery(model, injection, version=""):
    changes = load_changes(model, injection, version)
    grouped = changes.groupby(["gain", "channel"])
    signed, se = grouped["signed_error_change"].mean(), grouped["signed_error_change"].apply(single_split_se)
    stats = pd.DataFrame({"signal": grouped["signal_change"].mean(), "signed": signed, "low": signed - 1.96 * se, "high": signed + 1.96 * se})
    return (100 * (np.exp(stats) - 1)).reset_index()


def plot_recovery(version, default_name, letters="ABCD", svg_path=None, null_version=None):
    if null_version is None and version.startswith("_split") and not version.endswith("_null"):
        null_version = f"{version}_null"
    channels = {"single": list(single_strength.index[:n_channels]), "mixed": list(mixed_strength.index[:n_channels])}
    colors = {channel: f"C{i}" for i, channel in enumerate(dict.fromkeys(channels["single"] + channels["mixed"]))}
    fig, axd = plt.subplot_mosaic([["A", "B"], ["C", "D"]], figsize=(10, 9), layout="constrained")
    panels = {"A": ("LaBraM", "single"), "B": ("ridge", "single"), "C": ("LaBraM", "mixed"), "D": ("ridge", "mixed")}
    for key, (model, injection) in panels.items():
        ax = axd[key]
        points = recovery(model, injection, version)
        if version.endswith("_null"):
            points = points[points["gain"] == points["gain"].iloc[0]]
        for channel in channels[injection]:
            rows = points[points["channel"] == channel].sort_values("gain")
            ax.errorbar(rows["signal"], rows["signed"], yerr=[rows["signed"] - rows["low"], rows["high"] - rows["signed"]],
                        marker="o", capsize=3, color=colors[channel], label=channel)
        if null_version is not None:
            null = load_changes(model, injection, null_version)
            null = null[(null.index.get_level_values("gain") == null.index.get_level_values("gain")[0])
                        & null.index.get_level_values("channel").isin(channels[injection])]
            by_channel = null.groupby(level="channel")["signed_error_change"]
            low, high = 100 * (np.exp(by_channel.mean().mean() + np.array([-1.96, 1.96]) * by_channel.apply(single_split_se).mean()) - 1)
            ax.axhspan(low, high, color="gray", alpha=0.2, linewidth=0, label="null ± 1.96 SE")
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.axvline(0, color="gray", linewidth=0.8)
        ax.set_xlabel("signal change (%)")
        ax.set_ylabel("signed error change (%)")
        ax.set_title(f"{model}, {'single source' if injection == 'single' else 'mixed injection'}")
        ax.legend(loc="upper right").get_frame().set_edgecolor("black")
    for left, right in (("A", "B"), ("C", "D")):
        x_limits, y_limits = [*axd[left].get_xlim(), *axd[right].get_xlim()], [*axd[left].get_ylim(), *axd[right].get_ylim()]
        axd[right].sharex(axd[left])
        axd[right].sharey(axd[left])
        axd[left].set_xlim(min(x_limits), max(x_limits))
        axd[left].set_ylim(min(y_limits), max(y_limits))
    for key, letter in zip("ABCD", letters):
        axd[key].text(-0.12, 1.05, letter, transform=axd[key].transAxes, fontsize=14, fontweight="bold", va="bottom", gid="panel_label")
    if svg_path is not None:
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(svg_path, bbox_inches="tight")
    plt.show()


same_trials_svg = settings.SUBFIGURES_DIR / "injection_signed_error_same_trials_BCDE.svg"
plot_recovery("", "injection_signed_error_same_trials", letters="BCDE", svg_path=same_trials_svg,
              null_version="_split{seed}_null")

topomap_gain = 0.25
topomap_dir = settings.SUBFIGURES_DIR
composed_svg = settings.THESIS_FIGURE_DIR / "injection_signed_error_same_trials_topomaps.svg"

topomap_dir.mkdir(parents=True, exist_ok=True)
info = create_topomap_info()
ch_names = [name.split(' ')[-1].split('-')[0] for name in settings.CHORDER_STANDARD]
topomap_svgs = {}
for injection, gain, title in (("single", topomap_gain, f"single source, {100 * topomap_gain:+g} %"),
                               ("mixed", mixed_gain, f"mixed injection ×{mixed_gain:g}")):
    per_channel = pd.read_csv(output_roots["LaBraM"] / model_name / f"{injection}_{head_model}" / "injection.csv")
    per_channel = per_channel[(per_channel["band"] == band) & np.isclose(per_channel["gain"], gain)]
    values = (100 * (np.exp(per_channel.groupby("channel")["signal_change"].median()) - 1)).reindex(ch_names).to_numpy(dtype=float)
    limit = np.nanmax(np.abs(values))
    fig, ax = plt.subplots(figsize=(3, 3))
    mne.viz.plot_topomap(values, info, axes=ax, show=False, vlim=(-limit, limit), cmap="RdBu_r")
    ax.set_title(title)
    topomap_svgs[injection] = topomap_dir / f"injection_power_change_{injection}.svg"
    fig.savefig(topomap_svgs[injection], bbox_inches="tight")
    plt.close(fig)

figure = sc.SVG(same_trials_svg, fix_mpl=True)
maps = [sc.SVG(topomap_svgs[injection], fix_mpl=True) for injection in ("single", "mixed")]
scale = min(1.0, figure.width / 2 / max(m.width for m in maps))
top = max(m.height for m in maps) * scale
panels = [m.move(i * figure.width / 2 + (figure.width / 2 - m.width * scale) / 2, 0).scale(scale) for i, m in enumerate(maps)]
composed_svg.parent.mkdir(parents=True, exist_ok=True)
sc.Figure(f"{figure.width}px", f"{top + figure.height}px", *panels, figure.move(0, top),
          sc.Text("A", 2, 16, size=14, weight="bold", font="sans-serif")).save(composed_svg)
