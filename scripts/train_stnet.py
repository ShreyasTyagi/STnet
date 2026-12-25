"""Train the final STNet policy head across AE=1 + AE=0 clips, save models/STnet.pt, and export C header."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from offload.models.stnet import STNet
from offload.rl.baselines import always_gap8, always_offload, evaluate_policy, jump_threshold
from offload.rl.dqn import train_dqn
from offload.rl.env import OffloadEnv, load_all_clips, load_data
from scripts.export_rl_c import export_to_c_header


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lam", type=float, default=0.10)
    ap.add_argument("--delay-s", type=float, default=0.075)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--gamma", type=float, default=0.90)
    ap.add_argument("--out-pt", default="models/STnet.pt")
    ap.add_argument("--out-h", default="firmware/stm32_datacap/include/rl_offload_policy.h")
    args = ap.parse_args()

    # Load AE=1 clips + AE=0 striped_full_seleves (chronological 80/20 with 15-frame guard)
    ae1_train = load_all_clips(train=True, use_emb=False)
    ae1_test = load_all_clips(train=False, use_emb=False)

    s_df = pd.read_csv("data/session_20261210_164913/striped_full_seleves/rl_data.csv")
    ae0_train = [load_data("striped_full_seleves", s_df, train=True, train_fract=0.8, guard=15)]
    ae0_test = [load_data("striped_full_seleves", s_df, train=False, train_fract=0.8, guard=15)]

    train_env = OffloadEnv(ae1_train + ae0_train, lam=args.lam, delay_s=args.delay_s)
    agent = train_dqn(train_env, episodes=args.episodes, gamma=args.gamma)

    # Assemble STNet with frozen STnetBackbone + trained policy head
    stnet = STNet.from_checkpoints()
    stnet.policy.load_state_dict(agent.online_net.state_dict())
    stnet.policy.eval()
    stnet.save(args.out_pt)

    # Export matching C header
    tmp_policy = Path(args.out_pt).with_suffix(".policy_tmp.pt")
    agent.save(str(tmp_policy))
    export_to_c_header(tmp_policy, Path(args.out_h))
    tmp_policy.unlink(missing_ok=True)

    # Evaluate on both AE=1 and AE=0 held-out test splits
    for split_name, clips in [("AE=1 Test (3 clips)", ae1_test), ("AE=0 Test (striped_full_seleves)", ae0_test)]:
        env = OffloadEnv(clips, lam=args.lam, delay_s=args.delay_s)
        print(f"\n=== {split_name} ===")
        for name, fn in [
            ("always_gap8", always_gap8),
            ("jump_0.05", lambda s: jump_threshold(s, 0.05)),
            ("jump_0.10", lambda s: jump_threshold(s, 0.10)),
            ("always_offload", always_offload),
            ("STNet (final)", lambda s: agent.select_action(s, eval_mode=True)),
        ]:
            r = evaluate_policy(env, fn)
            print(f"{name:18s} | MAE={r['mae_xy']:.4f}m | offload={100*r['offload_rate']:5.1f}% | reward={r['mean_reward']:.4f}")


if __name__ == "__main__":
    main()
