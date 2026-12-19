"""CLI entrypoint for training, sweeping lambda, and plotting Pareto curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from offload.rl.baselines import always_gap8, always_offload, evaluate_policy, jump_threshold
from offload.rl.dqn import train_dqn
from offload.rl.env import OffloadEnv, load_all_clips
from offload.rl.tabular_q import train_tabular_q


def _print_row(name: str, res: dict[str, float]) -> None:
    print(
        f"{name:22s} | MAE={res['mae_xy']:.4f}m | offload={100*res['offload_rate']:5.1f}% | "
        f"reward={res['mean_reward']:.4f}"
    )


def _plot_pareto(summary: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    # Baselines
    b = summary["baselines"]
    ax.scatter([100 * b["always_gap8"]["offload_rate"]], [b["always_gap8"]["mae_xy"]], marker="s", s=70, label="Always GAP8")
    ax.scatter([100 * b["always_offload"]["offload_rate"]], [b["always_offload"]["mae_xy"]], marker="*", s=110, label="Always Offload")
    jx = [100 * b[k]["offload_rate"] for k in sorted(b) if k.startswith("jump_")]
    jy = [b[k]["mae_xy"] for k in sorted(b) if k.startswith("jump_")]
    ax.plot(jx, jy, "o--", label="Jump Threshold")

    for key, label, marker in [
        ("tabular_q", "Tabular Q", "^-"),
        ("dqn_state", "Double DQN (8-dim state)", "d-"),
        ("dqn_emb", "Double DQN (+Frontnet PCA-16 emb)", "o-"),
    ]:
        pts = sorted(summary[key], key=lambda r: r["offload_rate"])
        ax.plot([100 * p["offload_rate"] for p in pts], [p["mae_xy"] for p in pts], marker, linewidth=2, label=label)

    ax.set_xlabel("Offload Rate (%)")
    ax.set_ylabel("Tracking MAE_xy (m)")
    ax.set_title("GAP8 vs. NPU Server Offloading Pareto Curve (Held-Out Test)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["baselines", "tabular", "dqn", "sweep"], default="sweep")
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--delay-s", type=float, default=0.075)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--out-dir", default="results/rl_offload")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_state = load_all_clips(train=True, use_emb=False)
    test_state = load_all_clips(train=False, use_emb=False)
    train_emb = load_all_clips(train=True, use_emb=True)
    test_emb = load_all_clips(train=False, use_emb=True)

    if args.mode in ("baselines", "tabular", "dqn"):
        train_env = OffloadEnv(train_emb, lam=args.lam, delay_s=args.delay_s)
        test_env = OffloadEnv(test_emb, lam=args.lam, delay_s=args.delay_s)
        if args.mode == "baselines":
            for name, fn in [
                ("always_gap8", always_gap8),
                ("always_offload", always_offload),
                ("jump_0.03", lambda s: jump_threshold(s, 0.03)),
                ("jump_0.05", lambda s: jump_threshold(s, 0.05)),
                ("jump_0.10", lambda s: jump_threshold(s, 0.10)),
                ("jump_0.15", lambda s: jump_threshold(s, 0.15)),
            ]:
                _print_row(name, evaluate_policy(test_env, fn))
        elif args.mode == "tabular":
            agent = train_tabular_q(train_env, episodes=args.episodes, gamma=args.gamma)
            _print_row("tabular_q", evaluate_policy(test_env, lambda s: agent.select_action(s, eval_mode=True)))
        else:
            agent = train_dqn(train_env, episodes=args.episodes, gamma=args.gamma)
            _print_row("double_dqn_emb", evaluate_policy(test_env, lambda s: agent.select_action(s, eval_mode=True)))
        return

    # Full sweep + checkpoints + Pareto plot
    b_env = OffloadEnv(test_state, lam=0.05, delay_s=args.delay_s)
    baselines = {}
    for name, fn in [
        ("always_gap8", always_gap8),
        ("always_offload", always_offload),
        ("jump_0.03", lambda s: jump_threshold(s, 0.03)),
        ("jump_0.05", lambda s: jump_threshold(s, 0.05)),
        ("jump_0.10", lambda s: jump_threshold(s, 0.10)),
        ("jump_0.15", lambda s: jump_threshold(s, 0.15)),
        ("jump_0.25", lambda s: jump_threshold(s, 0.25)),
    ]:
        baselines[name] = evaluate_policy(b_env, fn)
        _print_row(name, baselines[name])

    summary: dict = {"baselines": baselines, "tabular_q": [], "dqn_state": [], "dqn_emb": []}
    for lam in (0.02, 0.05, 0.10, 0.20, 0.40):
        print(f"\n=== lam={lam:.2f} ===", flush=True)
        tab = train_tabular_q(OffloadEnv(train_state, lam=lam, delay_s=args.delay_s), episodes=args.episodes, gamma=args.gamma)
        r_tab = evaluate_policy(OffloadEnv(test_state, lam=lam, delay_s=args.delay_s), lambda s: tab.select_action(s, eval_mode=True))
        r_tab["lam"] = lam
        summary["tabular_q"].append(r_tab)
        _print_row("tabular_q", r_tab)

        dqn_s = train_dqn(OffloadEnv(train_state, lam=lam, delay_s=args.delay_s), episodes=args.episodes, gamma=args.gamma)
        r_s = evaluate_policy(OffloadEnv(test_state, lam=lam, delay_s=args.delay_s), lambda s: dqn_s.select_action(s, eval_mode=True))
        r_s["lam"] = lam
        summary["dqn_state"].append(r_s)
        dqn_s.save(str(out_dir / f"dqn_state_lam_{lam:.2f}.pt"))
        _print_row("dqn_state", r_s)

        dqn_e = train_dqn(OffloadEnv(train_emb, lam=lam, delay_s=args.delay_s), episodes=args.episodes, gamma=args.gamma)
        r_e = evaluate_policy(OffloadEnv(test_emb, lam=lam, delay_s=args.delay_s), lambda s: dqn_e.select_action(s, eval_mode=True))
        r_e["lam"] = lam
        summary["dqn_emb"].append(r_e)
        dqn_e.save(str(out_dir / f"dqn_emb_lam_{lam:.2f}.pt"))
        _print_row("dqn_emb (+Frontnet)", r_e)

    (out_dir / "pareto_metrics.json").write_text(json.dumps(summary, indent=2))
    _plot_pareto(summary, out_dir / "pareto_curve.png")
    print(f"\nSaved checkpoints, metrics, and Pareto curve to {out_dir}")


if __name__ == "__main__":
    main()
