"""Export the best trained Double DQN policy (8->64->64->2 MLP) to a standalone C99 header."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch


def _fmt_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1).astype(np.float32)
    vals = ", ".join(f"{v:.8e}f" for v in flat)
    return f"static const float {name}[{len(flat)}] = {{{vals}}};\n"


def export_to_c_header(ckpt_path: Path, out_header: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"]
    state_dim = int(ckpt["state_dim"])
    if state_dim != 8:
        raise ValueError(f"Expected 8-dim state policy for C export, got {state_dim}")

    w0 = sd["net.0.weight"].numpy()  # (64, 8)
    b0 = sd["net.0.bias"].numpy()    # (64,)
    w2 = sd["net.2.weight"].numpy()  # (64, 64)
    b2 = sd["net.2.bias"].numpy()    # (64,)
    w4 = sd["net.4.weight"].numpy()  # (2, 64)
    b4 = sd["net.4.bias"].numpy()    # (2,)

    lines = [
        "/* Auto-generated Double DQN offloading policy (8 -> 64 -> 64 -> 2). */",
        f"/* Source checkpoint: {ckpt_path} */",
        "#ifndef RL_OFFLOAD_POLICY_H",
        "#define RL_OFFLOAD_POLICY_H",
        "",
        _fmt_array("RL_W0", w0),
        _fmt_array("RL_B0", b0),
        _fmt_array("RL_W1", w2),
        _fmt_array("RL_B1", b2),
        _fmt_array("RL_W2", w4),
        _fmt_array("RL_B2", b4),
        "static inline void rl_q_values(const float s[8], float q_out[2]) {",
        "    float h0[64];",
        "    float h1[64];",
        "    for (int i = 0; i < 64; ++i) {",
        "        float acc = RL_B0[i];",
        "        const float *row = &RL_W0[i * 8];",
        "        for (int j = 0; j < 8; ++j) acc += row[j] * s[j];",
        "        h0[i] = acc > 0.0f ? acc : 0.0f;",
        "    }",
        "    for (int i = 0; i < 64; ++i) {",
        "        float acc = RL_B1[i];",
        "        const float *row = &RL_W1[i * 64];",
        "        for (int j = 0; j < 64; ++j) acc += row[j] * h0[j];",
        "        h1[i] = acc > 0.0f ? acc : 0.0f;",
        "    }",
        "    for (int i = 0; i < 2; ++i) {",
        "        float acc = RL_B2[i];",
        "        const float *row = &RL_W2[i * 64];",
        "        for (int j = 0; j < 64; ++j) acc += row[j] * h1[j];",
        "        q_out[i] = acc;",
        "    }",
        "}",
        "",
        "/* Returns 1 to offload full frame, 0 to use local GAP8 output. */",
        "static inline int rl_should_offload(",
        "    float gx, float gy, float dx, float dy,",
        "    float innov_x, float innov_y, float age_s, float busy",
        ") {",
        "    const float s[8] = {gx, gy, dx, dy, innov_x, innov_y, age_s, busy};",
        "    float q[2];",
        "    rl_q_values(s, q);",
        "    return q[1] > q[0] ? 1 : 0;",
        "}",
        "",
        "#endif /* RL_OFFLOAD_POLICY_H */",
        "",
    ]
    out_header.parent.mkdir(parents=True, exist_ok=True)
    out_header.write_text("\n".join(lines))
    print(f"Exported {ckpt_path} -> {out_header} ({out_header.stat().st_size} bytes)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="results/rl_offload/dqn_state_lam_0.10.pt")
    ap.add_argument("--out", default="firmware/stm32_datacap/include/rl_offload_policy.h")
    args = ap.parse_args()
    export_to_c_header(Path(args.ckpt), Path(args.out))


if __name__ == "__main__":
    main()
