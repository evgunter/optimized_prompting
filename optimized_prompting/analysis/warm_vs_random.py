"""Analyze warm-start vs random-start GCG comparison experiment."""

import json
import statistics
from pathlib import Path

import plotly.graph_objects as go

DEFAULT_EXPERIMENT_DIR = Path(".experiments/warm-start-comparison")


def load_history(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


def main(experiment_dir: Path | None = None):
    base = experiment_dir or DEFAULT_EXPERIMENT_DIR
    warm_runs = []
    random_runs = []

    for i in range(10):
        warm_path = base / "gcg_warm" / f"run_{i}" / "history.jsonl"
        random_path = base / "gcg_random" / f"run_{i}" / "history.jsonl"
        if warm_path.exists():
            warm_runs.append(load_history(warm_path))
        if random_path.exists():
            random_runs.append(load_history(random_path))

    print(f"Loaded {len(warm_runs)} warm-start runs, {len(random_runs)} random-start runs")

    # === Statistics ===
    warm_final_losses = [r[-1]["loss"] for r in warm_runs]
    random_final_losses = [r[-1]["loss"] for r in random_runs]

    warm_step0_losses = [r[0]["loss"] for r in warm_runs]
    random_step0_losses = [r[0]["loss"] for r in random_runs]

    summary = {
        "warm_start": {
            "n_runs": len(warm_runs),
            "step_0_loss": {
                "mean": statistics.mean(warm_step0_losses),
                "std": statistics.stdev(warm_step0_losses) if len(warm_step0_losses) > 1 else 0,
                "min": min(warm_step0_losses),
                "max": max(warm_step0_losses),
            },
            "final_loss": {
                "mean": statistics.mean(warm_final_losses),
                "std": statistics.stdev(warm_final_losses) if len(warm_final_losses) > 1 else 0,
                "min": min(warm_final_losses),
                "max": max(warm_final_losses),
            },
            "final_texts": [r[-1]["text"] for r in warm_runs],
        },
        "random_start": {
            "n_runs": len(random_runs),
            "step_0_loss": {
                "mean": statistics.mean(random_step0_losses),
                "std": statistics.stdev(random_step0_losses) if len(random_step0_losses) > 1 else 0,
                "min": min(random_step0_losses),
                "max": max(random_step0_losses),
            },
            "final_loss": {
                "mean": statistics.mean(random_final_losses),
                "std": statistics.stdev(random_final_losses) if len(random_final_losses) > 1 else 0,
                "min": min(random_final_losses),
                "max": max(random_final_losses),
            },
            "final_texts": [r[-1]["text"] for r in random_runs],
        },
    }

    print("\n=== Step 0 Loss (starting point) ===")
    print(f"  Warm:   {summary['warm_start']['step_0_loss']['mean']:.4f} +/- {summary['warm_start']['step_0_loss']['std']:.4f}")
    print(f"  Random: {summary['random_start']['step_0_loss']['mean']:.4f} +/- {summary['random_start']['step_0_loss']['std']:.4f}")

    print("\n=== Final Loss ===")
    print(f"  Warm:   {summary['warm_start']['final_loss']['mean']:.4f} +/- {summary['warm_start']['final_loss']['std']:.4f}  (range: {summary['warm_start']['final_loss']['min']:.4f} - {summary['warm_start']['final_loss']['max']:.4f})")
    print(f"  Random: {summary['random_start']['final_loss']['mean']:.4f} +/- {summary['random_start']['final_loss']['std']:.4f}  (range: {summary['random_start']['final_loss']['min']:.4f} - {summary['random_start']['final_loss']['max']:.4f})")

    # Save summary
    analysis_dir = base / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    with open(analysis_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {analysis_dir / 'summary.json'}")

    # === Plotly figure ===
    fig = go.Figure()

    # Individual warm-start trajectories
    for i, run in enumerate(warm_runs):
        steps = run
        fig.add_trace(go.Scatter(
            x=[s["step"] for s in steps],
            y=[s["loss"] for s in steps],
            mode="lines",
            line=dict(color="rgba(31, 119, 180, 0.2)", width=1),
            name=f"Warm run {i}",
            legendgroup="warm",
            showlegend=(i == 0),
        ))

    # Individual random-start trajectories
    for i, run in enumerate(random_runs):
        steps = run
        fig.add_trace(go.Scatter(
            x=[s["step"] for s in steps],
            y=[s["loss"] for s in steps],
            mode="lines",
            line=dict(color="rgba(255, 127, 14, 0.2)", width=1),
            name=f"Random run {i}",
            legendgroup="random",
            showlegend=(i == 0),
        ))

    # Mean trajectories
    # Align by step number
    max_steps = max(len(r) for r in warm_runs + random_runs)

    warm_by_step = {}
    for run in warm_runs:
        for s in run:
            step = s["step"]
            warm_by_step.setdefault(step, []).append(s["loss"])

    random_by_step = {}
    for run in random_runs:
        for s in run:
            step = s["step"]
            random_by_step.setdefault(step, []).append(s["loss"])

    warm_mean_steps = sorted(warm_by_step.keys())
    warm_mean_losses = [statistics.mean(warm_by_step[s]) for s in warm_mean_steps]

    random_mean_steps = sorted(random_by_step.keys())
    random_mean_losses = [statistics.mean(random_by_step[s]) for s in random_mean_steps]

    fig.add_trace(go.Scatter(
        x=warm_mean_steps,
        y=warm_mean_losses,
        mode="lines",
        line=dict(color="rgb(31, 119, 180)", width=3),
        name="Warm (mean)",
        legendgroup="warm",
    ))

    fig.add_trace(go.Scatter(
        x=random_mean_steps,
        y=random_mean_losses,
        mode="lines",
        line=dict(color="rgb(255, 127, 14)", width=3),
        name="Random (mean)",
        legendgroup="random",
    ))

    fig.update_layout(
        title="GCG Loss Trajectories: Warm Start vs Random Start (100 steps, 10 runs each)",
        xaxis_title="GCG Step",
        yaxis_title="Cross-Entropy Loss",
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        margin=dict(b=100),
        width=900,
        height=600,
    )

    fig.write_html(str(analysis_dir / "loss_trajectories.html"))
    print(f"Saved plot to {analysis_dir / 'loss_trajectories.html'}")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
