"""STNet: Merged GAP8 STnet (x, y) + Double DQN offloading policy (action)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from offload.models.stnet_backbone import STnetBackbone
from offload.rl.dqn import QNetwork


class STNet(nn.Module):
    """Unified network outputting (x, y, action) from (frame_160x96, history6).

    Inputs:
      frame:    (B, 1, 96, 160) float32 in [0, 255]
      history6: (B, 6) float32 = [dx, dy, innov_x, innov_y, age_s, busy]
    Outputs:
      x:      (B,) meters forward
      y:      (B,) meters lateral
      action: (B,) int64 (0 = keep GAP8, 1 = offload full frame)
    """

    def __init__(self, backbone: STnetBackbone, policy: QNetwork) -> None:
        super().__init__()
        self.name = "STNet"
        self.backbone = backbone
        self.policy = policy

    @classmethod
    def from_checkpoints(
        cls,
        backbone_ckpt: str | Path = "models/stnet_backbone.pt",
        policy_ckpt: str | Path = "results/rl_clean/dqn_state9_lam0.10.pt",
    ) -> "STNet":
        f_ck = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)
        backbone = STnetBackbone.from_config(
            f_ck.get("config_name", "160x32"),
            head_mode=f_ck.get("head_mode", "unorm"),
            dropout=0.0,
        )
        sd = f_ck["model_state_dict"] if "model_state_dict" in f_ck else f_ck["fp32_ema_state_dict"]
        backbone.load_state_dict(sd)
        backbone.eval()

        p_ck = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
        policy = QNetwork(int(p_ck["state_dim"]), int(p_ck["n_actions"]))
        policy.load_state_dict(p_ck["state_dict"])
        policy.eval()

        return cls(backbone=backbone, policy=policy)

    def forward(
        self, frame: torch.Tensor, history6: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.backbone(frame)
        x = raw[:, 0]
        if self.backbone.head_mode in ("unorm", "unorm_sincos"):
            y = -raw[:, 1] * x
        else:
            y = raw[:, 1]
        state8 = torch.cat([x.unsqueeze(1), y.unsqueeze(1), history6], dim=1)
        q = self.policy(state8)
        action = torch.argmax(q, dim=-1)
        return x, y, action

    def save(self, path: str | Path = "models/STnet.pt") -> None:
        torch.save(
            {
                "name": self.name,
                "config_name": "160x32",
                "head_mode": self.backbone.head_mode,
                "state_dim": int(self.policy.net[0].in_features),
                "n_actions": int(self.policy.net[-1].out_features),
                "backbone_state_dict": self.backbone.state_dict(),
                "policy_state_dict": self.policy.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path = "models/STnet.pt") -> "STNet":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        backbone = STnetBackbone.from_config(
            ck.get("config_name", "160x32"),
            head_mode=ck.get("head_mode", "unorm"),
            dropout=0.0,
        )
        backbone.load_state_dict(ck["backbone_state_dict"])
        backbone.eval()
        policy = QNetwork(int(ck["state_dim"]), int(ck["n_actions"]))
        policy.load_state_dict(ck["policy_state_dict"])
        policy.eval()
        return cls(backbone=backbone, policy=policy)


UNIFIED_ARCHS = ("direct_concat", "gap_fusion", "bottleneck")


class UnifiedSTNet(nn.Module):
    """Single unified GAP8-compatible NN taking (frame_160x96, prior7) -> (x, y, action).

    Unlike two-stage STNet, all 7 auxiliary inputs are known *before* running
    the CNN on frame t:
      prior7 = [prev_x, prev_y, kf_x, kf_y, age_s, busy, last_rtt_s]

    In a single forward pass, the STnet CNN trunk + pose head predicts (x, y),
    computes the 9-dim KF state [x, y, x-prev_x, y-prev_y, kf_x-x, kf_y-y, age_s, busy, last_rtt_s],
    and fuses it (optionally with pooled/bottleneck visual features) into the Q-head.

    Architectures (all GAP8/NEMO/DORY-compatible Conv2d/BN/ReLU/Pool/Linear):
      - 'direct_concat': [state9] -> 64 -> 64 -> 2
      - 'gap_fusion':    [state9, AvgPool(feat)->16] -> 64 -> 32 -> 2
      - 'bottleneck':    [state9, Flatten(feat)->32] -> 64 -> 64 -> 2
    """

    def __init__(
        self,
        arch: str = "gap_fusion",
        config_name: str = "160x32",
        head_mode: str = "unorm",
        n_actions: int = 2,
        prior_dim: int = 7,
    ) -> None:
        super().__init__()
        if arch not in UNIFIED_ARCHS:
            raise ValueError(f"Unknown arch '{arch}', expected one of {UNIFIED_ARCHS}")
        self.name = "STnet"
        self.arch = str(arch)
        self.config_name = str(config_name)
        self.head_mode = str(head_mode)
        self.n_actions = int(n_actions)
        self.prior_dim = int(prior_dim)
        state_dim = 2 + self.prior_dim  # x, y, dx, dy, innov_x, innov_y, age_s, busy[, last_rtt_s]

        self.backbone = STnetBackbone.from_config(
            config_name=self.config_name,
            head_mode=self.head_mode,
            dropout=0.0,
        )

        feat_dim = self.backbone.fc_nodes  # 1920 for 160x32
        feat_ch = self.backbone.c * 4      # 128 for 160x32

        if self.arch == "direct_concat":
            self.vis_pool = None
            self.vis_proj = None
            in_dim = state_dim
            self.policy_head = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, self.n_actions),
            )
        elif self.arch == "gap_fusion":
            self.vis_pool = nn.AdaptiveAvgPool2d((1, 1))
            self.vis_proj = nn.Sequential(
                nn.Linear(feat_ch, 16),
                nn.ReLU(),
            )
            in_dim = state_dim + 16
            self.policy_head = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, self.n_actions),
            )
        else:  # bottleneck
            self.vis_pool = None
            self.vis_proj = nn.Sequential(
                nn.Linear(feat_dim, 32),
                nn.ReLU(),
            )
            in_dim = state_dim + 32
            self.policy_head = nn.Sequential(
                nn.Linear(in_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, self.n_actions),
            )

    @classmethod
    def from_pretrained_backbone(
        cls,
        arch: str = "gap_fusion",
        backbone_ckpt: str | Path = "models/stnet_backbone.pt",
        policy_ckpt: str | Path | None = None,
    ) -> "UnifiedSTNet":
        f_ck = torch.load(backbone_ckpt, map_location="cpu", weights_only=False)
        model = cls(
            arch=arch,
            config_name=f_ck.get("config_name", "160x32"),
            head_mode=f_ck.get("head_mode", "unorm"),
        )
        sd = f_ck["model_state_dict"] if "model_state_dict" in f_ck else f_ck["fp32_ema_state_dict"]
        model.backbone.load_state_dict(sd)
        if policy_ckpt is not None and arch == "direct_concat":
            p_ck = torch.load(policy_ckpt, map_location="cpu", weights_only=False)
            model.policy_head.load_state_dict(p_ck["state_dict"])
        return model

    def _decode_xy(self, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = raw[:, 0]
        if self.head_mode in ("unorm", "unorm_sincos"):
            y = -raw[:, 1] * x
        else:
            y = raw[:, 1]
        return x, y

    def forward_train(
        self, frame: torch.Tensor, prior: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (raw_pose, x, y, q_values) in one forward pass."""
        feat = self.backbone._forward_trunk(frame)
        flat = feat.flatten(1)
        raw_pose = self.backbone.fc(flat)
        x, y = self._decode_xy(raw_pose)

        # prior = [prev_x, prev_y, kf_x, kf_y, age_s, busy, (last_rtt_s)]
        dx = x - prior[:, 0]
        dy = y - prior[:, 1]
        innov_x = prior[:, 2] - x
        innov_y = prior[:, 3] - y
        cols = [x, y, dx, dy, innov_x, innov_y, prior[:, 4], prior[:, 5]]
        if prior.shape[1] > 6:
            cols.append(prior[:, 6])
        state = torch.stack(cols, dim=1)

        if self.vis_proj is not None:
            if self.vis_pool is not None:
                v_in = self.vis_pool(feat).flatten(1)
            else:
                v_in = flat
            vis = self.vis_proj(v_in)
            fused = torch.cat([state, vis], dim=1)
        else:
            fused = state

        q_values = self.policy_head(fused)
        return raw_pose, x, y, q_values

    def forward(
        self, frame: torch.Tensor, prior: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Inference forward: returns (x, y, action)."""
        _, x, y, q_values = self.forward_train(frame, prior)
        action = torch.argmax(q_values, dim=-1)
        return x, y, action

    def save(self, path: str | Path = "models/STnet.pt", extra_meta: dict | None = None) -> None:
        payload = {
            "name": self.name,
            "arch": self.arch,
            "config_name": self.config_name,
            "head_mode": self.head_mode,
            "n_actions": self.n_actions,
            "prior_dim": self.prior_dim,
            "state_dict": self.state_dict(),
        }
        if extra_meta:
            payload["meta"] = extra_meta
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> "UnifiedSTNet":
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = cls(
            arch=ck["arch"],
            config_name=ck.get("config_name", "160x32"),
            head_mode=ck.get("head_mode", "unorm"),
            n_actions=int(ck.get("n_actions", 2)),
            prior_dim=int(ck.get("prior_dim", 6)),
        )
        model.load_state_dict(ck["state_dict"])
        model.eval()
        return model


STnet = UnifiedSTNet
