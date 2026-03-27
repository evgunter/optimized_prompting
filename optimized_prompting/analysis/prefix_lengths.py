"""Analyze prefix-length scaling experiment."""

import json
import math
import statistics
from pathlib import Path

import plotly.graph_objects as go

def log_space_stats(values):
    """Compute geometric mean and asymmetric CI of the mean in log space."""
    log_vals = [math.log(v) for v in values if v > 0]
    if not log_vals:
        return 0, 0, 0
    n = len(log_vals)
    log_mean = statistics.mean(log_vals)
    log_se = statistics.stdev(log_vals) / math.sqrt(n) if n > 1 else 0
    mean = math.exp(log_mean)
    upper = math.exp(log_mean + log_se) - mean
    lower = mean - math.exp(log_mean - log_se)
    return mean, lower, upper


DEFAULT_EXPERIMENT_DIR = Path(".experiments/warm-start-comparison")

COLORS = {
    2: ("rgba(148, 103, 189, 0.25)", "rgb(148, 103, 189)"),
    4: ("rgba(214, 39, 40, 0.25)", "rgb(214, 39, 40)"),
    8: ("rgba(255, 127, 14, 0.25)", "rgb(255, 127, 14)"),
    16: ("rgba(44, 160, 44, 0.25)", "rgb(44, 160, 44)"),
    20: ("rgba(31, 119, 180, 0.25)", "rgb(31, 119, 180)"),
    32: ("rgba(227, 119, 194, 0.25)", "rgb(227, 119, 194)"),
    64: ("rgba(188, 189, 34, 0.25)", "rgb(188, 189, 34)"),
}


def load_runs(condition_dir: Path) -> list[list[dict]]:
    runs = []
    i = 0
    while (condition_dir / f"run_{i}" / "history.jsonl").exists():
        with open(condition_dir / f"run_{i}" / "history.jsonl") as f:
            entries = [json.loads(line) for line in f]
        if entries:  # skip empty files
            runs.append(entries)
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


def main(experiment_dir: Path | None = None):
    base = experiment_dir or DEFAULT_EXPERIMENT_DIR
    analysis = base / "analysis"
    analysis.mkdir(exist_ok=True)

    lengths = [2, 4, 8, 16, 20, 32, 64]
    all_runs = {}
    for L in lengths:
        if L == 20:
            all_runs[L] = load_runs(base / "gcg_random")
        else:
            all_runs[L] = load_runs(base / f"gcg_random_len{L}")

    # Print summary
    print("=== Prefix Length Scaling ===")
    print(f"{'Length':>6}  {'N':>3}  {'Step 0 Loss':>12}  {'Final Loss':>20}  {'Final Texts'}")
    for L in lengths:
        runs = all_runs[L]
        finals = [r[-1]["loss"] for r in runs]
        step0s = [r[0]["loss"] for r in runs]
        f_std = statistics.stdev(finals) if len(finals) > 1 else 0
        s0_mean = statistics.mean(step0s)
        f_mean = statistics.mean(finals)
        texts = [repr(r[-1]["text"][:40]) for r in runs]
        print(f"{L:>6}  {len(runs):>3}  {s0_mean:>12.4f}  {f_mean:.4f}±{f_std:.4f} ({min(finals):.4f}-{max(finals):.4f})")

    # Trajectories plot
    fig = go.Figure()
    for L in lengths:
        runs = all_runs[L]
        light, solid = COLORS[L]
        n = len(runs)
        for i, run in enumerate(runs):
            fig.add_trace(go.Scatter(
                x=[s["step"] for s in run],
                y=[s["loss"] for s in run],
                customdata=[s.get("text", "")[:120] for s in run],
                hovertemplate="step %{x}, loss %{y:.4f}<br>%{customdata}<extra></extra>",
                mode="lines",
                line=dict(color=light, width=1),
                name=f"{L} tokens (run {i})",
                legendgroup=f"len{L}",
                showlegend=(i == 0),
            ))
        mean_steps, mean_losses = mean_trajectory(runs)
        fig.add_trace(go.Scatter(
            x=mean_steps,
            y=mean_losses,
            mode="lines",
            line=dict(color=solid, width=3),
            name=f"{L} tokens (mean, n={n})",
            legendgroup=f"len{L}",
        ))

    fig.update_layout(
        title="GCG Loss by Prefix Length (random init)",
        xaxis_title="GCG Step",
        yaxis_title="Cross-Entropy Loss",
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        width=1000,
        height=650,
        margin=dict(b=120),
    )
    fig.write_html(str(analysis / "loss_by_prefix_length.html"))
    print(f"\nSaved: {analysis / 'loss_by_prefix_length.html'}")

    # Find the last step common to all lengths
    min_final_step = min(
        min(run[-1]["step"] for run in runs)
        for runs in all_runs.values()
    )

    def loss_at_step(run, step):
        """Get loss at a specific step, or the last entry if step not reached."""
        by_step = {s["step"]: s["loss"] for s in run}
        return by_step.get(step, run[-1]["loss"])

    # Bar chart of loss at common step vs length (log-space CIs)
    fig2 = go.Figure()
    means = []
    lowers = []
    uppers = []
    for L in lengths:
        losses = [loss_at_step(r, min_final_step) for r in all_runs[L]]
        m, lo, hi = log_space_stats(losses)
        means.append(m)
        lowers.append(lo)
        uppers.append(hi)

    ns = [len(all_runs[L]) for L in lengths]
    fig2.add_trace(go.Bar(
        x=[f"{L} (n={n})" for L, n in zip(lengths, ns)],
        y=means,
        error_y=dict(type="data", array=uppers, arrayminus=lowers),
        marker_color=[COLORS[L][1] for L in lengths],
    ))
    fig2.update_layout(
        title=f"GCG Loss at Step {min_final_step} vs Prefix Length (random init)",
        xaxis_title="Prefix Length (tokens)",
        yaxis_title="Cross-Entropy Loss (geometric mean ± 1 SE in log space)",
        width=700,
        height=500,
    )
    fig2.write_html(str(analysis / "final_loss_by_length.html"))
    print(f"Saved: {analysis / 'final_loss_by_length.html'}")

    # Log-log scaling law plot
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=lengths,
        y=means,
        mode="markers+lines",
        marker=dict(size=10, color=[COLORS[L][1] for L in lengths]),
        line=dict(color="gray", width=1),
        error_y=dict(type="data", array=uppers, arrayminus=lowers),
        text=[f"n={n}" for n in ns],
        textposition="top center",
    ))
    fig3.update_layout(
        title=f"GCG Loss at Step {min_final_step} vs Prefix Length — Log Scale",
        xaxis_title="Prefix Length (tokens)",
        yaxis_title="Cross-Entropy Loss",
        xaxis=dict(type="log", dtick="D1"),
        yaxis=dict(type="log"),
        width=800,
        height=600,
    )
    fig3.write_html(str(analysis / "scaling_law.html"))
    print(f"Saved: {analysis / 'scaling_law.html'}")

    # Also add log-scale toggle version of the trajectories
    fig_log = go.Figure(fig.to_dict())
    fig_log.update_layout(
        title="GCG Loss by Prefix Length — Log-Log (random init)",
        xaxis=dict(type="log"),
        yaxis=dict(type="log"),
        xaxis_title="GCG Step (log)",
        yaxis_title="Cross-Entropy Loss (log)",
        legend=dict(orientation="h", yanchor="top", y=-0.15, xanchor="center", x=0.5),
        width=1000,
        height=650,
        margin=dict(b=120),
    )
    fig_log.write_html(str(analysis / "loss_by_prefix_length_log.html"))
    print(f"Saved: {analysis / 'loss_by_prefix_length_log.html'}")

    # Bar chart and scaling law using each length's final step (log-space CIs)
    final_means = []
    final_lowers = []
    final_uppers = []
    final_steps = []
    for L in lengths:
        runs = all_runs[L]
        final_step = min(r[-1]["step"] for r in runs)
        final_steps.append(final_step)
        losses = [r[-1]["loss"] for r in runs]
        m, lo, hi = log_space_stats(losses)
        final_means.append(m)
        final_lowers.append(lo)
        final_uppers.append(hi)

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(
        x=[f"{L} (n={n}, {s+1} steps)" for L, n, s in zip(lengths, ns, final_steps)],
        y=final_means,
        error_y=dict(type="data", array=final_uppers, arrayminus=final_lowers),
        marker_color=[COLORS[L][1] for L in lengths],
    ))
    fig4.update_layout(
        title="GCG Final Loss vs Prefix Length (random init)",
        xaxis_title="Prefix Length (tokens)",
        yaxis_title="Cross-Entropy Loss (geometric mean ± 1 SE in log space)",
        width=700,
        height=500,
    )
    fig4.write_html(str(analysis / "final_loss_by_length_endstep.html"))
    print(f"Saved: {analysis / 'final_loss_by_length_endstep.html'}")

    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=lengths,
        y=final_means,
        mode="markers+lines",
        marker=dict(size=10, color=[COLORS[L][1] for L in lengths]),
        line=dict(color="gray", width=1),
        error_y=dict(type="data", array=final_uppers, arrayminus=final_lowers),
        text=[f"n={n}, {s+1} steps" for n, s in zip(ns, final_steps)],
        textposition="top center",
        hovertemplate="N=%{x} tokens<br>loss=%{y:.4f}<br>%{text}<extra></extra>",
    ))
    fig5.update_layout(
        title="GCG Final Loss vs Prefix Length — Log Scale",
        xaxis_title="Prefix Length (tokens)",
        yaxis_title="Cross-Entropy Loss (geometric mean ± 1 SE in log space)",
        xaxis=dict(type="log", dtick="D1"),
        yaxis=dict(type="log"),
        width=800,
        height=600,
    )
    fig5.write_html(str(analysis / "scaling_law_endstep.html"))
    print(f"Saved: {analysis / 'scaling_law_endstep.html'}")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
