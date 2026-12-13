"""Train or load the occupancy LSTM, simulate four controllers, save metrics and figures.

Usage:
    python main.py --epochs 50

``--epochs`` is the maximum number of training epochs when no checkpoint exists.
Early stopping from ``LSTMConfig.patience`` still applies. If
``models/lstm_occupancy.pt`` is already present it is loaded.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d  # noqa: F401  registers the 3d projection
import numpy as np
import pandas as pd
import torch
from torch import nn

from config import DEFAULT_CONFIG, Config
from control_sim import (
    METHOD_ORDER,
    MamdaniEnergyFIS,
    RoomSimResult,
    run_controllers,
)
from data_model import (
    LSTMOccupancyForecaster,
    TorchOccupancyPredictor,
    app_dir,
    load_or_generate_data,
    make_dataloaders,
    occupancy_model_path,
    prepare_sequences,
    train_lstm,
)

COLORS = {
    "fixed_schedule": "#4C78A8",
    "pid": "#F58518",
    "reactive_flc": "#54A24B",
    "lstm_mamdani": "#E45756",
}

# metric key, csv header, latex header
METRICS: Tuple[Tuple[str, str, str], ...] = (
    ("total_kwh", "Total kWh", "Total (kWh)"),
    ("daily_kwh", "Daily kWh/day", "Daily (kWh/day)"),
    ("peak_kw", "Peak kW", "Peak (kW)"),
    ("comfort_satisfaction_pct", "Comfort Satisfaction %", r"Comfort (\%)"),
    ("comfort_violation", "Comfort Violation °C·h", r"Violation ($^\circ$C$\cdot$h)"),
    ("cost_j", "Cost J", r"Cost $J$"),
)

MF_COLORS = {
    "Low": "#4C78A8",
    "Medium": "#F58518",
    "High": "#E45756",
    "Negative": "#4C78A8",
    "Zero": "#54A24B",
    "Positive": "#E45756",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LSTM-Mamdani room energy control simulation")
    parser.add_argument("--epochs", type=int, default=50, help="Maximum LSTM training epochs (default: 50)")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_state(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def train_or_load(seq_bundle: dict, config: Config, epochs: int) -> nn.Module:
    """Load ``models/lstm_occupancy.pt`` when it exists; otherwise train and reload."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMOccupancyForecaster(config).to(device)
    path = occupancy_model_path()
    if path.is_file():
        try:
            model.load_state_dict(_load_state(path, device))
            model.eval()
            print(f"Loaded LSTM weights from {path}")
            return model
        except RuntimeError as exc:
            print(f"Checkpoint could not be loaded ({exc}). Retraining.")

    trained_cfg = replace(config, lstm=replace(config.lstm, max_epochs=int(epochs)))
    print(f"Training LSTM for up to {epochs} epochs...")
    train_loader, val_loader, test_loader = make_dataloaders(seq_bundle, trained_cfg)
    metrics = train_lstm(train_loader, val_loader, trained_cfg, test_loader=test_loader)
    printable = ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
    print(f"LSTM test metrics: {printable}")
    path = app_dir() / "models" / "lstm_occupancy.pt"
    model.load_state_dict(_load_state(path, device))
    model.eval()
    return model


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    mean = float(arr.mean()) if len(arr) else 0.0
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return mean, std


def collect_stats(results: Dict[str, List[RoomSimResult]]) -> Dict[str, Dict[str, Tuple[float, float]]]:
    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}
    for key, _label in METHOD_ORDER:
        stats[key] = {}
        rooms = results[key]
        for metric_key, _csv_name, _latex_name in METRICS:
            stats[key][metric_key] = _mean_std([room.metrics[metric_key] for room in rooms])
    return stats


def write_metrics_csv(stats: Dict[str, Dict[str, Tuple[float, float]]], path: Path) -> None:
    rows = []
    for key, label in METHOD_ORDER:
        row = {"method": label}
        for metric_key, csv_name, _latex_name in METRICS:
            mean, std = stats[key][metric_key]
            row[csv_name] = f"{mean:.2f} ± {std:.2f}"
        rows.append(row)
    frame = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def write_metrics_latex(stats: Dict[str, Dict[str, Tuple[float, float]]], path: Path) -> None:
    headers = " & ".join(["Method"] + [latex for _key, _csv, latex in METRICS])
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Test-split control performance (mean $\pm$ standard deviation across rooms).}",
        r"\label{tab:control_metrics}",
        r"\begin{tabular}{lrrrrrr}",
        r"\hline",
        headers + r" \\",
        r"\hline",
    ]
    for key, label in METHOD_ORDER:
        cells = [label]
        for metric_key, _csv_name, _latex_name in METRICS:
            mean, std = stats[key][metric_key]
            cells.append(f"{mean:.2f} $\\pm$ {std:.2f}")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _style_axes(ax: plt.Axes) -> None:
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#B0B0B0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white", edgecolor="none", pad_inches=0.15)
    plt.close(fig)


def plot_baseline(results: Dict[str, List[RoomSimResult]], path: Path) -> None:
    keys = [key for key, _label in METHOD_ORDER]
    labels = [label for _key, label in METHOD_ORDER]
    x = np.arange(len(keys))
    energy, energy_err = [], []
    comfort, comfort_err = [], []
    for key in keys:
        e_mean, e_std = _mean_std([room.metrics["daily_kwh"] for room in results[key]])
        c_mean, c_std = _mean_std([room.metrics["comfort_violation"] for room in results[key]])
        energy.append(e_mean)
        energy_err.append(e_std)
        comfort.append(c_mean)
        comfort_err.append(c_std)
    colors = [COLORS[key] for key in keys]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8))
    axes[0].bar(x, energy, color=colors, yerr=energy_err, capsize=3, ecolor="#333333", width=0.72)
    axes[0].set_ylabel("Daily energy (kWh/day)")
    axes[0].set_title("Energy")
    axes[1].bar(x, comfort, color=colors, yerr=comfort_err, capsize=3, ecolor="#333333", width=0.72)
    axes[1].set_ylabel(r"Comfort violation ($^\circ$C$\cdot$h)")
    axes[1].set_title("Comfort")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylim(bottom=0.0)
        _style_axes(ax)
    fig.tight_layout()
    _save(fig, path)


def plot_ablation_sensitivity(
    results: Dict[str, List[RoomSimResult]],
    config: Config,
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9))

    abl_keys = ["reactive_flc", "lstm_mamdani"]
    abl_labels = ["Reactive FLC\n(raw $O(t)$)", "LSTM-Mamdani\n(predicted)"]
    x = np.arange(len(abl_keys))
    width = 0.36
    e_mean, e_std, v_mean, v_std = [], [], [], []
    for key in abl_keys:
        em, es = _mean_std([room.metrics["daily_kwh"] for room in results[key]])
        vm, vs = _mean_std([room.metrics["comfort_violation"] for room in results[key]])
        e_mean.append(em)
        e_std.append(es)
        v_mean.append(vm)
        v_std.append(vs)

    ax = axes[0]
    ax2 = ax.twinx()
    energy_bars = ax.bar(
        x - width / 2,
        e_mean,
        width,
        yerr=e_std,
        color="#4C78A8",
        capsize=3,
        ecolor="#333333",
        label="Daily energy (kWh/day)",
    )
    viol_bars = ax2.bar(
        x + width / 2,
        v_mean,
        width,
        yerr=v_std,
        color="#E45756",
        capsize=3,
        ecolor="#333333",
        label=r"Comfort violation ($^\circ$C$\cdot$h)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(abl_labels, fontsize=8)
    ax.set_ylabel("Daily energy (kWh/day)")
    ax2.set_ylabel(r"Comfort violation ($^\circ$C$\cdot$h)")
    ax.set_ylim(0.0, max(np.asarray(e_mean) + np.asarray(e_std)) * 1.35 + 1e-6)
    ax2.set_ylim(0.0, max(float(np.max(np.asarray(v_mean) + np.asarray(v_std))) * 1.45, 1.0))
    ax.set_title("Predictor ablation")
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, color="#B0B0B0")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    handles = [energy_bars, viol_bars]
    labels = [bar.get_label() for bar in handles]
    ax.legend(handles, labels, frameon=False, fontsize=8, loc="upper right")

    ratios = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    ax = axes[1]
    for key, label in METHOD_ORDER:
        means = []
        stds = []
        for ratio in ratios:
            costs = [room.metrics["total_kwh"] + float(ratio) * room.metrics["comfort_violation"] for room in results[key]]
            mean, std = _mean_std(costs)
            means.append(mean)
            stds.append(std)
        means_arr = np.asarray(means)
        stds_arr = np.asarray(stds)
        ax.plot(ratios, means_arr, color=COLORS[key], marker="o", markersize=4.0, linewidth=1.6, label=label)
        ax.fill_between(ratios, means_arr - stds_arr, means_arr + stds_arr, color=COLORS[key], alpha=0.12, linewidth=0)
    nominal = float(config.control.w2) / max(float(config.control.w1), 1e-9)
    ax.axvline(nominal, color="#666666", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(ratios)
    ax.set_xticklabels([f"{value:g}" for value in ratios])
    ax.set_xlabel(r"$\omega_2 / \omega_1$")
    ax.set_ylabel(r"Cost $J$ ($\omega_1 = 1$)")
    ax.set_title(r"Sensitivity of $J$")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="best")
    fig.tight_layout()
    _save(fig, path)


def _choose_day(frame: pd.DataFrame) -> pd.Timestamp:
    work = frame.copy()
    work["day"] = work["timestamp"].dt.floor("D")
    ranked: List[Tuple[int, int, pd.Timestamp]] = []
    for day, grp in work.groupby("day"):
        if len(grp) < 96:
            continue
        occ = grp.sort_values("timestamp")["occupancy"].to_numpy()
        changes = int(np.sum(occ[1:] != occ[:-1])) if len(occ) > 1 else 0
        weekday_rank = 0 if pd.Timestamp(day).dayofweek < 5 else 1
        ranked.append((weekday_rank, -changes, pd.Timestamp(day)))
    if not ranked:
        return pd.Timestamp(work["timestamp"].iloc[0]).floor("D")
    ranked.sort()
    return ranked[0][2]


def _day_slice(frame: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    mask = frame["timestamp"].dt.floor("D") == day
    return frame.loc[mask].sort_values("timestamp")


def plot_daily_trajectory(results: Dict[str, List[RoomSimResult]], path: Path) -> None:
    def _room_frame(method: str, room_id: Union[int, str]) -> pd.DataFrame:
        for room in results[method]:
            if room.room_id == room_id:
                return room.frame
        return results[method][0].frame

    room_id = 1 if any(room.room_id == 1 for room in results["pid"]) else results["pid"][0].room_id
    pid = _room_frame("pid", room_id)
    lstm = _room_frame("lstm_mamdani", room_id)
    day = _choose_day(pid)
    pid_day = _day_slice(pid, day)
    lstm_day = _day_slice(lstm, day)
    merged = pid_day.merge(lstm_day, on="timestamp", suffixes=("_pid", "_lstm"))
    hours = merged["timestamp"].dt.hour + merged["timestamp"].dt.minute / 60.0

    fig, axes = plt.subplots(4, 1, figsize=(8.4, 7.4), sharex=True)
    axes[0].step(hours, merged["occupancy_pid"], where="post", color="#222222", linewidth=1.4)
    axes[0].set_ylabel("Occupancy")
    axes[0].set_ylim(-0.05, 1.15)

    axes[1].plot(hours, merged["t_indoor_pid"], color=COLORS["pid"], linewidth=1.5, label="PID")
    axes[1].plot(hours, merged["t_indoor_lstm"], color=COLORS["lstm_mamdani"], linewidth=1.5, label="LSTM-Mamdani")
    axes[1].axhspan(23.0, 25.5, color="#54A24B", alpha=0.15, linewidth=0)
    axes[1].set_ylabel(r"$T_{\mathrm{indoor}}$ ($^\circ$C)")
    axes[1].legend(frameon=False, fontsize=8, loc="best")

    axes[2].plot(hours, merged["t_set_pid"], color=COLORS["pid"], linewidth=1.5, label="PID")
    axes[2].plot(hours, merged["t_set_lstm"], color=COLORS["lstm_mamdani"], linewidth=1.5, label="LSTM-Mamdani")
    axes[2].axhline(24.0, color="#888888", linestyle="--", linewidth=0.8)
    axes[2].set_ylabel(r"$T_{\mathrm{set}}$ ($^\circ$C)")

    axes[3].plot(hours, merged["d_light_pid"], color=COLORS["pid"], linewidth=1.5, label="PID")
    axes[3].plot(hours, merged["d_light_lstm"], color=COLORS["lstm_mamdani"], linewidth=1.5, label="LSTM-Mamdani")
    axes[3].set_ylabel(r"$D_{\mathrm{light}}$ (%)")
    axes[3].set_xlabel("Hour of day")
    axes[3].set_xlim(0.0, 24.0)
    axes[3].set_xticks([0, 4, 8, 12, 16, 20, 24])

    for ax in axes:
        _style_axes(ax)
    fig.suptitle(f"Room {room_id} trajectory ({day.strftime('%Y-%m-%d')})", fontsize=11)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.97))
    _save(fig, path)


def plot_fuzzy_surface(fis: MamdaniEnergyFIS, path: Path) -> None:
    memberships = fis.input_memberships()
    occ_grid, err_grid, t_table = fis.surface_t_set()
    occ_mesh, err_mesh = np.meshgrid(occ_grid, err_grid)
    t_mesh = t_table.T

    fig = plt.figure(figsize=(10.4, 4.8))
    grid = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.2], wspace=0.32, hspace=0.42)
    ax_occ = fig.add_subplot(grid[0, 0])
    ax_err = fig.add_subplot(grid[1, 0])
    ax_surf = fig.add_subplot(grid[:, 1], projection="3d")

    for name, universe, membership in memberships["occ_pred"]:
        color = MF_COLORS.get(name, "#333333")
        ax_occ.plot(universe, membership, color=color, linewidth=1.6, label=name)
        ax_occ.fill_between(universe, membership, color=color, alpha=0.12)
    ax_occ.set_title(r"Occupancy prediction")
    ax_occ.set_xlabel(r"$\hat{O}$")
    ax_occ.set_ylabel("Membership")
    ax_occ.set_xlim(0.0, 1.0)
    ax_occ.set_ylim(-0.02, 1.05)
    ax_occ.legend(frameon=False, fontsize=8)

    for name, universe, membership in memberships["thermal_error"]:
        color = MF_COLORS.get(name, "#333333")
        ax_err.plot(universe, membership, color=color, linewidth=1.6, label=name)
        ax_err.fill_between(universe, membership, color=color, alpha=0.12)
    ax_err.set_title(r"Thermal error")
    ax_err.set_xlabel(r"$e_t$ ($^\circ$C)")
    ax_err.set_ylabel("Membership")
    ax_err.set_xlim(-4.0, 4.0)
    ax_err.set_ylim(-0.02, 1.05)
    ax_err.legend(frameon=False, fontsize=8)

    surface = ax_surf.plot_surface(
        occ_mesh,
        err_mesh,
        t_mesh,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        alpha=0.96,
    )
    ax_surf.set_xlabel(r"$\hat{O}$")
    ax_surf.set_ylabel(r"$e_t$ ($^\circ$C)")
    ax_surf.set_zlabel(r"$T_{\mathrm{set}}$ ($^\circ$C)")
    ax_surf.set_title(r"Centroid surface of $T_{\mathrm{set}}$")
    ax_surf.view_init(elev=26, azim=-132)
    fig.colorbar(surface, ax=ax_surf, shrink=0.62, pad=0.12, label=r"$T_{\mathrm{set}}$ ($^\circ$C)")
    for ax in (ax_occ, ax_err):
        _style_axes(ax)
    _save(fig, path)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be a positive integer.")
    config = DEFAULT_CONFIG
    seed_everything(config.seed)

    print("Preparing apartment sequences...")
    df = load_or_generate_data(config=config)
    seq_bundle = prepare_sequences(df, config)
    test_df = seq_bundle["splits"]["test"]
    print(
        f"Rows={len(df):,}  train={len(seq_bundle['train'][0]):,}  "
        f"val={len(seq_bundle['val'][0]):,}  test={len(seq_bundle['test'][0]):,}"
    )

    model = train_or_load(seq_bundle, config, args.epochs)
    predictor = TorchOccupancyPredictor(model)
    results, fis = run_controllers(df, test_df, predictor, seq_bundle["scaler"], config)
    stats = collect_stats(results)

    results_dir = app_dir() / "results"
    figures_dir = results_dir / "figures"
    write_metrics_csv(stats, results_dir / "metrics_summary.csv")
    write_metrics_latex(stats, results_dir / "metrics_table.tex")
    plot_baseline(results, figures_dir / "fig_baseline_comparison.png")
    plot_ablation_sensitivity(results, config, figures_dir / "fig_ablation_sensitivity.png")
    plot_daily_trajectory(results, figures_dir / "fig_daily_trajectory.png")
    plot_fuzzy_surface(fis, figures_dir / "fig_fuzzy_mfs_surface.png")

    print(f"Wrote {results_dir / 'metrics_summary.csv'}")
    print(f"Wrote {results_dir / 'metrics_table.tex'}")
    for name in (
        "fig_baseline_comparison.png",
        "fig_ablation_sensitivity.png",
        "fig_daily_trajectory.png",
        "fig_fuzzy_mfs_surface.png",
    ):
        print(f"Wrote {figures_dir / name}")


if __name__ == "__main__":
    main()
