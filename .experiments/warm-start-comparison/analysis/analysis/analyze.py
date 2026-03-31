"""Analyze warm-start vs random-start GCG experiments."""

import json
import statistics
from pathlib import Path

import plotly.graph_objects as go

BASE = Path(__file__).resolve().parent.parent


def load_history(path: Path) -> list[dict]:
    """Load a history.jsonl file."""
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
    return records


def main():
    # Load all GCG histories
    warm_histories = []
    random_histories = []

    for i in range(10):
        warm_path = BASE / "gcg_warm" / f"run_{i}" / "history.jsonl"
        random_path = BASE / "gcg_random" / f"run_{i}" / "history.jsonl"

        if warm_path.exists():
            warm_histories.append(load_history(warm_path))
        else:
            print(f"WARNING: {warm_path} not found")

        if random_path.exists():
            random_histories.append(load_history(random_path))
        else:
            print(f"WARNING: {random_path} not found")

    print(f"Loaded {len(warm_histories)} warm runs, {len(random_histories)} random runs")

    # Filter out "final" entries for trajectory plotting (they have same step+1 as last real step)
    def get_trajectory(history):
        return [(r["step"], r["loss"]) for r in history if not r.get("final", False)]

    warm_trajectories = [get_trajectory(h) for h in warm_histories]
    random_trajectories = [get_trajectory(h) for h in random_histories]

    # Create Plotly figure
    fig = go.Figure()

    # Individual warm runs (light red)
    for i, traj in enumerate(warm_trajectories):
        steps, losses = zip(*traj)
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(losses),
            mode="lines",
            name=f"warm_{i}",
            line=dict(color="rgba(255, 80, 80, 0.25)", width=1),
            legendgroup="warm",
            showlegend=(i == 0),
            legendgrouptitle_text="Warm start",
        ))

    # Individual random runs (light blue)
    for i, traj in enumerate(random_trajectories):
        steps, losses = zip(*traj)
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(losses),
            mode="lines",
            name=f"random_{i}",
            line=dict(color="rgba(80, 80, 255, 0.25)", width=1),
            legendgroup="random",
            showlegend=(i == 0),
            legendgrouptitle_text="Random start",
        ))

    # Compute mean trajectories
    def mean_trajectory(trajectories):
        # Align by step
        all_steps = sorted(set(s for traj in trajectories for s, _ in traj))
        mean_losses = []
        for step in all_steps:
            vals = []
            for traj in trajectories:
                step_dict = {s: l for s, l in traj}
                if step in step_dict:
                    vals.append(step_dict[step])
            if vals:
                mean_losses.append((step, statistics.mean(vals)))
        return mean_losses

    warm_mean = mean_trajectory(warm_trajectories)
    random_mean = mean_trajectory(random_trajectories)

    if warm_mean:
        steps, losses = zip(*warm_mean)
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(losses),
            mode="lines",
            name="Warm mean",
            line=dict(color="red", width=3),
            legendgroup="warm",
        ))

    if random_mean:
        steps, losses = zip(*random_mean)
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(losses),
            mode="lines",
            name="Random mean",
            line=dict(color="blue", width=3),
            legendgroup="random",
        ))

    fig.update_layout(
        title="GCG Loss Trajectories: Warm Start (from soft prompt) vs Random Start",
        xaxis_title="Step",
        yaxis_title="Loss",
        template="plotly_white",
        width=1000,
        height=600,
    )

    fig.write_html(str(BASE / "analysis" / "loss_trajectories.html"))
    print(f"Saved loss_trajectories.html")

    # Compute statistics
    def get_final_loss(history):
        """Get the final loss from a history (either the 'final' entry or last entry)."""
        for r in reversed(history):
            if r.get("final", False):
                return r["loss"]
        return history[-1]["loss"]

    def get_step0_loss(history):
        return history[0]["loss"]

    warm_finals = [get_final_loss(h) for h in warm_histories]
    random_finals = [get_final_loss(h) for h in random_histories]
    warm_step0 = [get_step0_loss(h) for h in warm_histories]
    random_step0 = [get_step0_loss(h) for h in random_histories]

    def compute_stats(values):
        return {
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
            "values": values,
        }

    warm_final_stats = compute_stats(warm_finals)
    random_final_stats = compute_stats(random_finals)
    warm_step0_stats = compute_stats(warm_step0)
    random_step0_stats = compute_stats(random_step0)

    # Simple t-test (Welch's)
    n_w = len(warm_finals)
    n_r = len(random_finals)
    mean_w = warm_final_stats["mean"]
    mean_r = random_final_stats["mean"]
    var_w = warm_final_stats["std"] ** 2
    var_r = random_final_stats["std"] ** 2

    if var_w > 0 or var_r > 0:
        t_stat = (mean_w - mean_r) / ((var_w / n_w + var_r / n_r) ** 0.5)
    else:
        t_stat = 0.0

    summary = {
        "num_warm_runs": len(warm_histories),
        "num_random_runs": len(random_histories),
        "num_steps_per_run": len(warm_trajectories[0]) if warm_trajectories else 0,
        "warm_start_text": None,  # will be filled manually
        "step0_loss": {
            "warm": {k: v for k, v in warm_step0_stats.items() if k != "values"},
            "random": {k: v for k, v in random_step0_stats.items() if k != "values"},
        },
        "final_loss": {
            "warm": {k: v for k, v in warm_final_stats.items() if k != "values"},
            "random": {k: v for k, v in random_final_stats.items() if k != "values"},
        },
        "t_statistic": t_stat,
        "warm_better": mean_w < mean_r,
        "warm_final_losses": warm_finals,
        "random_final_losses": random_finals,
        "warm_step0_losses": warm_step0,
        "random_step0_losses": random_step0,
    }

    with open(BASE / "analysis" / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary.json")

    # Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    print(f"\nStep 0 losses:")
    print(f"  Warm:   mean={warm_step0_stats['mean']:.4f} std={warm_step0_stats['std']:.4f} "
          f"[{warm_step0_stats['min']:.4f}, {warm_step0_stats['max']:.4f}]")
    print(f"  Random: mean={random_step0_stats['mean']:.4f} std={random_step0_stats['std']:.4f} "
          f"[{random_step0_stats['min']:.4f}, {random_step0_stats['max']:.4f}]")
    print(f"\nFinal losses:")
    print(f"  Warm:   mean={warm_final_stats['mean']:.4f} std={warm_final_stats['std']:.4f} "
          f"[{warm_final_stats['min']:.4f}, {warm_final_stats['max']:.4f}]")
    print(f"  Random: mean={random_final_stats['mean']:.4f} std={random_final_stats['std']:.4f} "
          f"[{random_final_stats['min']:.4f}, {random_final_stats['max']:.4f}]")
    print(f"\nWelch's t-statistic: {t_stat:.4f}")
    print(f"Warm start {'better' if mean_w < mean_r else 'worse'} (lower loss = better)")
    print(f"Difference: {mean_r - mean_w:.4f}")


if __name__ == "__main__":
    main()
