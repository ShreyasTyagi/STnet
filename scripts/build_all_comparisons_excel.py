"""Build a master multi-tab Excel workbook (results/all_comparisons_summary.xlsx) of all verified comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill


HDR_FILL = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
HDR_FONT = Font(bold=True, color="FFFFFF")


def _style_sheet(ws) -> None:
    for col_idx in range(1, ws.max_column + 1):
        c = ws.cell(row=1, column=col_idx)
        c.fill = HDR_FILL
        c.font = HDR_FONT
        c.alignment = Alignment(horizontal="center")
    for col in ws.columns:
        max_len = max(len(str(cell.value or "")) for cell in col)
        ws.column_dimensions[col[0].column_letter].width = min(max_len + 4, 48)


def main() -> None:
    wb = openpyxl.Workbook()

    # 1. New Test Set (from results/test_set_comparison.xlsx)
    ws1 = wb.active
    ws1.title = "1. New Test Set"
    src_wb = openpyxl.load_workbook("results/test_set_comparison.xlsx")
    src_ws = src_wb.active
    for row in src_ws.iter_rows(values_only=True):
        ws1.append(list(row))
    _style_sheet(ws1)

    # 2. STnet Final & Dynamic Delay Evolution
    ws2 = wb.create_sheet("2. STnet Evolution")
    ws2.append([
        "Experiment", "Arch", "LR", "Epochs", "Params",
        "AE=1 MAE (m)", "AE=1 Offload (%)", "AE=1 Pose MAE (m)",
        "AE=0 MAE (m)", "AE=0 Offload (%)", "AE=0 Pose MAE (m)",
        "Avg Reward",
    ])
    for exp_name, path in [
        ("Fixed 75ms delay (sweep best)", "results/unified_stnet_sweep/sweep_results.json"),
        ("Dynamic WiFi+NPU delay", "results/stnet_dynamic_delay/sweep_results.json"),
        ("Final kalman2 + rewind + dynamic delay", "results/stnet_kalman2_final/sweep_results.json"),
    ]:
        recs = json.loads(Path(path).read_text())
        if exp_name.startswith("Fixed"):
            recs = [recs[0]]
        for r in recs:
            ws2.append([
                exp_name, r["arch"], r["lr"], r["epochs"], r["params"],
                round(r["ae1_mae"], 4), round(100 * r["ae1_offload"], 1), round(r["ae1_pose_mae"], 4),
                round(r["ae0_mae"], 4), round(100 * r["ae0_offload"], 1), round(r["ae0_pose_mae"], 4),
                round(r["avg_reward"], 4),
            ])
    _style_sheet(ws2)

    # 3. Full 27-Config Arch x LR x Epoch Sweep
    ws3 = wb.create_sheet("3. Arch LR Epoch Sweep")
    ws3.append([
        "Arch", "LR", "Epochs", "Params",
        "AE=1 MAE (m)", "AE=1 Offload (%)", "AE=1 Pose MAE (m)",
        "AE=0 MAE (m)", "AE=0 Offload (%)", "AE=0 Pose MAE (m)",
        "Avg Reward", "Time (s)",
    ])
    for r in json.loads(Path("results/unified_stnet_sweep/sweep_results.json").read_text()):
        ws3.append([
            r["arch"], r["lr"], r["epochs"], r["params"],
            round(r["ae1_mae"], 4), round(100 * r["ae1_offload"], 1), round(r["ae1_pose_mae"], 4),
            round(r["ae0_mae"], 4), round(100 * r["ae0_offload"], 1), round(r["ae0_pose_mae"], 4),
            round(r["avg_reward"], 4), round(r["elapsed_s"], 1),
        ])
    _style_sheet(ws3)

    # 4. RL Baselines & Pareto Sweep
    ws4 = wb.create_sheet("4. RL Baselines & Pareto")
    ws4.append(["Method", "Lambda", "MAE_xy (m)", "Offload Rate (%)", "Mean Reward"])
    pm = json.loads(Path("results/rl_offload/pareto_metrics.json").read_text())
    for name, b in pm["baselines"].items():
        ws4.append([name, "-", round(b["mae_xy"], 4), round(100 * b["offload_rate"], 2), round(b["mean_reward"], 4)])
    for key in ("tabular_q", "dqn_state", "dqn_emb"):
        for r in pm.get(key, []):
            ws4.append([key, r["lam"], round(r["mae_xy"], 4), round(100 * r["offload_rate"], 2), round(r["mean_reward"], 4)])
    _style_sheet(ws4)

    # 5. IDSIA Baseline Datasets (Task 1 & Task 2)
    ws5 = wb.create_sheet("5. IDSIA Baseline Datasets")
    ws5.append(["Dataset", "Model", "Frames", "RMSE_xy (m)", "RMSE_x (m)", "RMSE_y (m)", "MAE_xy (m)", "Notes"])
    pe = json.loads(Path("results/pulp_eval_summary.json").read_text())
    for mname, m in pe["task2_strangers_test"].items():
        ws5.append([
            "160x96StrangersTestset (Test)", mname, m["n"],
            round(m["rmse_xy"], 4), round(m["rmse_x"], 4), round(m["rmse_y"], 4), round(m["mae_xy"], 4),
            "4,028 labeled test frames",
        ])
    m_st = pe["task1_train_stnet_dory"]
    ws5.append([
        "160x96OthersTrainsetAug (Train)", "Deployed STnet (stnet_gap8 INT8 DORY)", m_st["n"],
        round(m_st["rmse_xy"], 4), round(m_st["rmse_x"], 4), round(m_st["rmse_y"], 4), round(m_st["mae_xy"], 4),
        "Full 26,290 train frames",
    ])
    m_srv = pe["task1_train_server_npu"]
    ws5.append([
        "160x96OthersTrainsetAug (Train)", "Server NPU (YOLOv8s-pose + MeTRAbs)", m_srv["n"],
        round(m_srv["rmse_xy"], 4), round(m_srv["rmse_x"], 4), round(m_srv["rmse_y"], 4), round(m_srv["mae_xy"], 4),
        f"det={100*m_srv['det_rate']:.1f}% (96x160 padded, HM01B0 K)",
    ])
    _style_sheet(ws5)

    # 6. Live Sessions & Server Latency
    ws6 = wb.create_sheet("6. Live Sessions & NPU")
    ws6.append([
        "Session", "Device", "Duration (s)", "Total Cam Frames",
        "Frames Offloaded", "Offload (%)", "Avg Rate (Hz)",
        "Detections (%)", "NPU Med (ms)", "NPU P95 (ms)",
        "GAP8 vs NPU MAE (m)", "GAP8 vs NPU RMSE (m)",
    ])
    for spath in sorted(Path("results/live_sessions").glob("*/session_summary.json")):
        s = json.loads(spath.read_text())
        ws6.append([
            spath.parent.name, s.get("ov_device"), s.get("duration_s"),
            s.get("total_camera_frames", "-"),
            s.get("frames_offloaded", s.get("offloaded_frames")),
            s.get("offload_pct", "-"),
            s.get("avg_offload_hz"),
            s.get("server_detection_pct"),
            s.get("npu_infer_med_ms"),
            s.get("npu_infer_p95_ms"),
            s.get("gap8_vs_srv_mae_xy_m"),
            s.get("gap8_vs_srv_rmse_xy_m"),
        ])
    _style_sheet(ws6)

    out_path = Path("results/all_comparisons_summary.xlsx")
    wb.save(out_path)
    print(f"Saved master Excel workbook -> {out_path} ({len(wb.sheetnames)} sheets: {wb.sheetnames})")


if __name__ == "__main__":
    main()
