"""Extended analysis: add repeated-target prompt conditions to comparison."""

import json
import statistics
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

DEFAULT_EXPERIMENT_DIR = Path(".experiments/warm-start-comparison")


def load_runs(condition_dir: Path) -> list[list[dict]]:
    runs = []
    i = 0
    while (condition_dir / f"run_{i}" / "history.jsonl").exists():
        with open(condition_dir / f"run_{i}" / "history.jsonl") as f:
            runs.append([json.loads(line) for line in f])
        i += 1
    return runs


def mean_trajectory(runs):
    by_step = {}
    for run in runs:
        for s in run:
            by_step.setdefault(s["step"], []).append(s["loss"])
    steps = sorted(by_step.keys())
    means = [statistics.mean(by_step[s]) for s in steps]
    return steps, means


def add_condition(fig, runs, color_light, color_solid, name, legendgroup):
    for i, run in enumerate(runs):
        steps = run
        fig.add_trace(go.Scatter(
            x=[s["step"] for s in steps],
            y=[s["loss"] for s in steps],
            mode="lines",
            line=dict(color=color_light, width=1),
            name=f"{name} run {i}",
            legendgroup=legendgroup,
            showlegend=(i == 0),
        ))
    mean_steps, mean_losses = mean_trajectory(runs)
    fig.add_trace(go.Scatter(
        x=mean_steps,
        y=mean_losses,
        mode="lines",
        line=dict(color=color_solid, width=3),
        name=f"{name} (mean)",
        legendgroup=legendgroup,
    ))


def print_stats(name, runs):
    step0 = [r[0]["loss"] for r in runs]
    final = [r[-1]["loss"] for r in runs]
    s0_std = statistics.stdev(step0) if len(step0) > 1 else 0
    f_std = statistics.stdev(final) if len(final) > 1 else 0
    print(f"  {name:25s}  step0={statistics.mean(step0):.4f}±{s0_std:.4f}  final={statistics.mean(final):.4f}±{f_std:.4f}  (range {min(final):.4f}-{max(final):.4f})")


def main(experiment_dir: Path | None = None):
    base = experiment_dir or DEFAULT_EXPERIMENT_DIR
    analysis = base / "analysis"
    analysis.mkdir(exist_ok=True)

    warm = load_runs(base / "gcg_warm")
    random = load_runs(base / "gcg_random")
    repeat_period = load_runs(base / "gcg_repeat_period")
    repeat_noperiod = load_runs(base / "gcg_repeat_noperiod")
    repeat_pooled = repeat_period + repeat_noperiod

    print(f"Loaded: {len(warm)} warm, {len(random)} random, {len(repeat_period)} repeat-period, {len(repeat_noperiod)} repeat-noperiod")

    print("\n=== Statistics ===")
    print_stats("Warm (NN-decoded)", warm)
    print_stats("Random", random)
    print_stats("Repeat (w/ periods)", repeat_period)
    print_stats("Repeat (no periods)", repeat_noperiod)
    print_stats("Repeat (pooled)", repeat_pooled)

    # Colors
    WARM_LIGHT = "rgba(31, 119, 180, 0.2)"
    WARM_SOLID = "rgb(31, 119, 180)"
    RANDOM_LIGHT = "rgba(255, 127, 14, 0.2)"
    RANDOM_SOLID = "rgb(255, 127, 14)"
    REPEAT_LIGHT = "rgba(44, 160, 44, 0.2)"
    REPEAT_SOLID = "rgb(44, 160, 44)"
    PERIOD_LIGHT = "rgba(44, 160, 44, 0.2)"
    PERIOD_SOLID = "rgb(44, 160, 44)"
    NOPERIOD_LIGHT = "rgba(214, 39, 40, 0.2)"
    NOPERIOD_SOLID = "rgb(214, 39, 40)"

    # === Figure 1: All four conditions (repeat pooled) ===
    fig1 = go.Figure()
    add_condition(fig1, warm, WARM_LIGHT, WARM_SOLID, "Warm (NN-decoded)", "warm")
    add_condition(fig1, random, RANDOM_LIGHT, RANDOM_SOLID, "Random", "random")
    add_condition(fig1, repeat_pooled, REPEAT_LIGHT, REPEAT_SOLID, "Repeat target text", "repeat")
    fig1.update_layout(
        title="GCG Loss: Warm Start vs Random vs Repeated Target Text (100 steps)",
        xaxis_title="GCG Step",
        yaxis_title="Cross-Entropy Loss",
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(b=100),
        width=1000,
        height=600,
    )
    fig1.write_html(str(analysis / "loss_trajectories_v2.html"))
    print(f"\nSaved: {analysis / 'loss_trajectories_v2.html'}")

    # === Figure 2: Period vs no-period (not pooled) ===
    fig2 = go.Figure()
    add_condition(fig2, repeat_period, PERIOD_LIGHT, PERIOD_SOLID, "With periods (21 tok)", "period")
    add_condition(fig2, repeat_noperiod, NOPERIOD_LIGHT, NOPERIOD_SOLID, "No periods (19 tok)", "noperiod")
    fig2.update_layout(
        title="GCG Loss: Repeated Target — Periods vs No Periods",
        xaxis_title="GCG Step",
        yaxis_title="Cross-Entropy Loss",
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(b=100),
        width=1000,
        height=600,
    )
    fig2.write_html(str(analysis / "loss_period_vs_noperiod.html"))
    print(f"Saved: {analysis / 'loss_period_vs_noperiod.html'}")

    # Save extended summary
    def condition_stats(runs, name):
        step0 = [r[0]["loss"] for r in runs]
        final = [r[-1]["loss"] for r in runs]
        return {
            "name": name,
            "n_runs": len(runs),
            "step_0_loss": {"mean": statistics.mean(step0), "std": statistics.stdev(step0) if len(step0) > 1 else 0},
            "final_loss": {
                "mean": statistics.mean(final),
                "std": statistics.stdev(final) if len(final) > 1 else 0,
                "min": min(final),
                "max": max(final),
            },
            "final_texts": [r[-1]["text"] for r in runs],
        }

    summary = {
        "warm_start": condition_stats(warm, "Warm (NN-decoded)"),
        "random_start": condition_stats(random, "Random"),
        "repeat_period": condition_stats(repeat_period, "Repeat w/ periods (21 tok)"),
        "repeat_noperiod": condition_stats(repeat_noperiod, "Repeat no periods (19 tok)"),
        "repeat_pooled": condition_stats(repeat_pooled, "Repeat pooled"),
    }
    with open(analysis / "summary_v2.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved: {analysis / 'summary_v2.json'}")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
