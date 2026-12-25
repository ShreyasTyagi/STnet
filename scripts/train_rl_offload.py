"""CLI entrypoint for training, sweeping lambda, and plotting Pareto curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from offload.models.stnet_backbone import (
    STnetBackbone,
    decode_pose_outputs,
    preprocess_frame_for_gap8,
)
from offload.rl.baselines import always_gap8, always_offload, evaluate_policy, jump_threshold
from offload.rl.dqn import DoubleDQNAgent, train_dqn
from offload.rl.env import Data, OffloadEnv, compute_real_delay_s, load_all_clips, load_raw_clip_data
from offload.rl.tabular_q import train_tabular_q


def _print_row(name: str, res: dict[str, float]) -> None:
    rmse_str = f" | RMSE={res['rmse_xy']:.4f}m" if "rmse_xy" in res else ""
    print(
        f"{name:22s} | MAE={res['mae_xy']:.4f}m{rmse_str} | offload={100*res['offload_rate']:5.1f}% | "
        f"reward={res['mean_reward']:.4f}",
        flush=True,
    )


def _infer_fresh_onboard(
    model: STnetBackbone,
    clip_dir: Path,
    frame_files: list[str],
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    n = len(frame_files)
    imgs = np.empty((n, 96, 160), dtype=np.float32)
    for i, rel in enumerate(frame_files):
        im = cv2.imread(str(clip_dir / rel), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(f"Missing frame {clip_dir / rel}")
        imgs[i] = preprocess_frame_for_gap8(im, target_h=96, target_w=160)

    onb_x = np.empty(n, dtype=np.float64)
    onb_y = np.empty(n, dtype=np.float64)
    model.eval()
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bx = torch.from_numpy(imgs[start:end]).unsqueeze(1).to(memory_format=torch.channels_last)
            raw = model(bx)
            px, py, _, _ = decode_pose_outputs(raw, head_mode=model.head_mode)
            onb_x[start:end] = px.cpu().numpy()
            onb_y[start:end] = py.cpu().numpy()
    return onb_x, onb_y


def _rollout_action_labels(
    agent: DoubleDQNAgent,
    items: list[tuple[str, str, pd.DataFrame, Data]],
    lam: float = 0.10,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rows: list[dict] = []
    all_errs: list[float] = []
    all_offs: list[int] = []
    all_acts: list[int] = []
    all_rews: list[float] = []

    agent.online_net.eval()
    with torch.no_grad():
        for rel_name, split_name, df_sl, data in items:
            env = OffloadEnv([data], lam=lam, delay_s=None)
            s = env.reset(0)
            done = False
            while not done:
                t = env.t
                prior7 = env.get_prior7()
                q_t = agent.online_net(torch.as_tensor(s, dtype=torch.float32).unsqueeze(0))[0].numpy()
                if not np.all(np.isfinite(q_t)):
                    raise RuntimeError(f"Non-finite Q-values on {rel_name} t={t}: {q_t}")
                action = int(np.argmax(q_t))
                ns, r, done, info = env.step(action)
                did_off = int(info["offloaded"])
                rows.append(
                    {
                        "clip": rel_name,
                        "split": split_name,
                        "seq": int(df_sl["seq"].iloc[t]),
                        "frame_file": str(df_sl["frame_file"].iloc[t]),
                        "ts_s": float(data.ts_s[t]),
                        "delay_s": float(data.delay_samples_s[t]) if data.delay_samples_s is not None else 0.0,
                        "prior0": float(prior7[0]),
                        "prior1": float(prior7[1]),
                        "prior2": float(prior7[2]),
                        "prior3": float(prior7[3]),
                        "prior4": float(prior7[4]),
                        "prior5": float(prior7[5]),
                        "prior6": float(prior7[6]),
                        "onb_x": float(data.gap8_x[t]),
                        "onb_y": float(data.gap8_y[t]),
                        "srv_x": float(data.srv_x[t]),
                        "srv_y": float(data.srv_y[t]),
                        "q0": float(q_t[0]),
                        "q1": float(q_t[1]),
                        "action_label": action,
                        "did_offload": did_off,
                    }
                )
                all_errs.append(float(info["err"]))
                all_offs.append(did_off)
                all_acts.append(action)
                all_rews.append(float(r))
                s = ns

    out_df = pd.DataFrame(rows)
    err_arr = np.asarray(all_errs, dtype=np.float64) if all_errs else np.zeros(0)
    stats = {
        "n": int(len(out_df)),
        "mae_xy": float(np.mean(err_arr)) if len(err_arr) else float("nan"),
        "rmse_xy": float(np.sqrt(np.mean(err_arr ** 2))) if len(err_arr) else float("nan"),
        "action1_rate": float(np.mean(all_acts)) if all_acts else float("nan"),
        "offload_rate": float(np.mean(all_offs)) if all_offs else float("nan"),
        "mean_reward": float(np.mean(all_rews)) if all_rews else float("nan"),
    }
    return out_df, stats


def _run_clean_pipeline(args: argparse.Namespace) -> None:
    """Step 4: Train Double DQN (state9, GAP8 kalman 2, raw GT, real delays) and generate action labels."""
    data_root = Path(args.data_root)
    raw_root = Path(args.raw_labels_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    ck = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    backbone = STnetBackbone.from_config(
        ck.get("config_name", "160x32"),
        head_mode=ck.get("head_mode", "unorm"),
        dropout=0.0,
    ).to(memory_format=torch.channels_last)
    backbone.load_state_dict(ck["model_state_dict"], strict=True)
    backbone.eval()

    csv_paths = sorted(raw_root.rglob("raw_metrabs_labels.csv"))
    if not csv_paths:
        raise SystemExit(f"No raw_metrabs_labels.csv files found under {raw_root}")

    train_items: list[tuple[str, str, pd.DataFrame, Data]] = []
    test20_items: list[tuple[str, str, pd.DataFrame, Data]] = []
    unseen_items: list[tuple[str, str, pd.DataFrame, Data]] = []
    clip_summaries: dict[str, dict] = {}
    guard = 15

    for csv_path in csv_paths:
        rel_name = str(csv_path.parent.relative_to(raw_root))
        df_raw = pd.read_csv(csv_path)
        n_raw = len(df_raw)
        det_mask = (
            (df_raw["srv_detected"] == 1)
            & np.isfinite(pd.to_numeric(df_raw["srv_x"], errors="coerce").to_numpy(dtype=np.float64))
            & np.isfinite(pd.to_numeric(df_raw["srv_y"], errors="coerce").to_numpy(dtype=np.float64))
        )
        df_clean = df_raw.loc[det_mask].reset_index(drop=True)
        n_clean = len(df_clean)
        print(f"[clip] {rel_name}: raw={n_raw} -> detected_valid={n_clean} (dropped {n_raw - n_clean})", flush=True)
        if n_clean < 20:
            print(f"  [skip] {rel_name}: < 20 valid detected rows", flush=True)
            clip_summaries[rel_name] = {"raw": n_raw, "kept": n_clean, "skipped": True}
            continue

        delay_s, delay_stats = compute_real_delay_s(df_clean, clip_name=rel_name)
        print(
            f"  [delay] tx={delay_stats['tx_ms']['median']:.1f}ms ping={delay_stats['ping_ms']['median']:.1f}ms "
            f"npu={delay_stats['npu_ms']['median']:.1f}ms -> total min={delay_stats['delay_ms']['min']:.1f} "
            f"med={delay_stats['delay_ms']['median']:.1f} p95={delay_stats['delay_ms']['p95']:.1f} "
            f"max={delay_stats['delay_ms']['max']:.1f} ms",
            flush=True,
        )

        onb_x, onb_y = _infer_fresh_onboard(
            backbone,
            data_root / rel_name,
            [str(f) for f in df_clean["frame_file"].tolist()],
        )
        clip_summaries[rel_name] = {
            "raw": n_raw,
            "kept": n_clean,
            "skipped": False,
            "delay_stats_ms": delay_stats,
        }

        if rel_name == "ae1_session/test set":
            d_un = load_raw_clip_data(rel_name, df_clean, onb_x, onb_y, delay_s, sl=None)
            unseen_items.append((rel_name, "unseen_test", df_clean, d_un))
        else:
            cut = int(n_clean * 0.8)
            if cut >= 5:
                sl_tr = slice(0, cut)
                d_tr = load_raw_clip_data(rel_name, df_clean, onb_x, onb_y, delay_s, sl=sl_tr)
                train_items.append((rel_name, "train", df_clean.iloc[sl_tr].reset_index(drop=True), d_tr))
            te_start = cut + guard
            if n_clean - te_start >= 5:
                sl_te = slice(te_start, n_clean)
                d_te = load_raw_clip_data(rel_name, df_clean, onb_x, onb_y, delay_s, sl=sl_te)
                test20_items.append((rel_name, "test20", df_clean.iloc[sl_te].reset_index(drop=True), d_te))

    train_clips = [it[3] for it in train_items]
    test20_clips = [it[3] for it in test20_items]
    unseen_clips = [it[3] for it in unseen_items]
    if not train_clips:
        raise RuntimeError("No training clips available for RL")

    train_env = OffloadEnv(train_clips, lam=args.lam, delay_s=None, seed=args.seed)
    state_dim = len(train_env.reset(0))
    if state_dim != 9:
        raise RuntimeError(f"Expected 9-dim state9, got {state_dim}")
    print(
        f"\n[rl] Training Double DQN (state_dim={state_dim}, lam={args.lam}, episodes={args.episodes}, "
        f"gamma={args.gamma}, lr=5e-4, batch=128) on {len(train_clips)} train clips...",
        flush=True,
    )
    agent = train_dqn(
        train_env,
        episodes=args.episodes,
        gamma=args.gamma,
        train_freq=8,
        batch_size=128,
        seed=args.seed,
    )
    ckpt_path = out_dir / f"dqn_state9_lam{args.lam:.2f}.pt"
    agent.save(str(ckpt_path))
    print(f"[rl] Saved checkpoint -> {ckpt_path}", flush=True)

    eval_results: dict[str, dict] = {"clip_summaries": clip_summaries}
    for split_label, clips in [("test20", test20_clips), ("unseen_testset", unseen_clips)]:
        if not clips:
            continue
        env_eval = OffloadEnv(clips, lam=args.lam, delay_s=None)
        print(f"\n=== Step 4 RL Evaluation: {split_label} ({len(clips)} clip(s)) ===", flush=True)
        res_map: dict[str, dict] = {}
        for name, fn in [
            ("always_gap8", always_gap8),
            ("jump_0.05", lambda s: jump_threshold(s, 0.05)),
            ("jump_0.10", lambda s: jump_threshold(s, 0.10)),
            ("always_offload", always_offload),
            ("dqn_state9", lambda s: agent.select_action(s, eval_mode=True)),
        ]:
            r = evaluate_policy(env_eval, fn)
            res_map[name] = r
            _print_row(name, r)

        per_clip: dict[str, dict] = {}
        for c in clips:
            ce = OffloadEnv([c], lam=args.lam, delay_s=None)
            per_clip[c.name] = evaluate_policy(ce, lambda s: agent.select_action(s, eval_mode=True))
        res_map["per_clip_dqn_state9"] = per_clip
        eval_results[split_label] = res_map

    # Generate greedy action labels for train, test20, and unseen_testset
    # Use consistent lam in rollout reward logging
    for label_name, items, csv_name in [
        ("train", train_items, "action_labels_train.csv"),
        ("test20", test20_items, "action_labels_test20.csv"),
        ("unseen_testset", unseen_items, "action_labels_unseen_testset.csv"),
    ]:
        if not items:
            continue
        df_lab, st = _rollout_action_labels(agent, items, lam=args.lam)
        out_csv = out_dir / csv_name
        df_lab.to_csv(out_csv, index=False)
        eval_results[f"action_labels_{label_name}"] = st
        print(
            f"[labels] {csv_name}: n={st['n']} | action1={100*st['action1_rate']:.1f}% | "
            f"offload={100*st['offload_rate']:.1f}% | MAE={st['mae_xy']:.4f}m | RMSE={st['rmse_xy']:.4f}m",
            flush=True,
        )

    (out_dir / "rl_eval_metrics.json").write_text(json.dumps(eval_results, indent=2) + "\n", encoding="utf-8")
    print(f"[save] RL eval JSON -> {out_dir / 'rl_eval_metrics.json'}", flush=True)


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
        ("dqn_emb", "Double DQN (+STnet PCA-16 emb)", "o-"),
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
    parser.add_argument("--clean-pipeline", action="store_true", help="Step 4: raw MeTRAbs + fresh base + real delays + GAP8 kalman 2")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--raw-labels-root", default="results/raw_labels")
    parser.add_argument("--backbone-ckpt", default="models/stnet_backbone.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lam", type=float, default=0.10)
    parser.add_argument("--delay-s", type=float, default=0.075)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--gamma", type=float, default=0.90)
    parser.add_argument("--out-dir", default="results/rl_offload")
    args = parser.parse_args()

    if args.clean_pipeline:
        _run_clean_pipeline(args)
        return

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
        _print_row("dqn_emb (+STnet)", r_e)

    (out_dir / "pareto_metrics.json").write_text(json.dumps(summary, indent=2))
    _plot_pareto(summary, out_dir / "pareto_curve.png")
    print(f"\nSaved checkpoints, metrics, and Pareto curve to {out_dir}")


if __name__ == "__main__":
    main()
