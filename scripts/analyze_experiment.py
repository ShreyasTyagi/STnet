#!/usr/bin/env python3
"""Generate all 4 diagnostics, empirical R_loc/R_srv, Wi-Fi summary, and Go/Yellow/Red Gate report."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from offload.analysis import (
    compute_direct_comparison,
    compute_error_decoupling,
    compute_glitch_stats,
    compute_static_table,
    evaluate_go_no_go,
    plot_error_decoupling,
    plot_dynamic_overlay,
    plot_frame_montage,
    plot_glitch_rates,
    plot_static_diagnostics,
    plot_wifi_diagnostics,
)


def _find_unified_csvs(root_dir: Path, variant_tag: str) -> list[Path]:
    direct = root_dir / f"unified_{variant_tag}.csv"
    if direct.exists():
        return [direct]
    return sorted(root_dir.glob(f"**/unified_{variant_tag}.csv"))


def _format_markdown_report(
    variant_tag: str,
    static_table: Optional[pd.DataFrame],
    static_summary: Optional[dict[str, Any]],
    glitch_by_clip: dict[str, dict[str, Any]],
    decoupling: Optional[dict[str, Any]],
    gate: dict[str, Any],
    wifi_summaries: dict[str, dict[str, Any]],
    direct_by_clip: Optional[dict[str, dict[str, Any]]] = None,
    direct_overall: Optional[dict[str, Any]] = None,
) -> str:
    verdict_line = (
        "## Comparison Summary: **GT-Free (Direct Frontnet vs. Server)**"
        if gate["verdict"] == "NO_GT"
        else f"## Gate Verdict: **{gate['verdict']} LIGHT**"
    )
    lines: list[str] = [
        f"# Two-Model Frame Check Report (`{variant_tag}`)",
        "",
        f"Generated: `{datetime.now().isoformat(timespec='seconds')}`",
        "",
        verdict_line,
        "",
        f"> {gate['reason']}",
        "",
        "### Go/No-Go Checklist",
    ]
    for k, v in gate["checks"].items():
        status = "N/A" if v is None else ("PASS" if v else "FAIL")
        lines.append(f"- `{k}`: **{status}**")

    if direct_by_clip:
        lines.extend(
            [
                "",
                "## Direct Model Comparison (GAP8 Frontnet vs. Server)",
                "",
                "| Clip | N | Srv det% | Infer med/P95 (ms) | GAP8 Allan std_x (cm) | Srv Allan std_x (cm) | Mean(Srv-GAP8) dx | XY Diff MAE | Corr x | GAP8 Glitch% | Srv Glitch% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        entries = list(direct_by_clip.items())
        if direct_overall and len(entries) > 1:
            entries.append(("ALL", direct_overall))
        for cname, dc in entries:
            gs = glitch_by_clip.get(cname)
            g_gl = f"{gs['gap8']['glitch_rate_pct']:.2f}%" if gs else "N/A"
            s_gl = f"{gs['server']['glitch_rate_pct']:.2f}%" if gs else "N/A"
            if cname == "ALL" and glitch_by_clip:
                total_p = sum(x["gap8"]["pairs"] for x in glitch_by_clip.values())
                g_c = sum(x["gap8"]["glitch_count"] for x in glitch_by_clip.values())
                s_p = sum(x["server"]["pairs"] for x in glitch_by_clip.values())
                s_c = sum(x["server"]["glitch_count"] for x in glitch_by_clip.values())
                g_gl = f"{(g_c / total_p * 100.0):.2f}%" if total_p else "N/A"
                s_gl = f"{(s_c / s_p * 100.0):.2f}%" if s_p else "N/A"

            def _fmt(val: float, fmt_s: str, scale: float = 1.0) -> str:
                return "N/A" if (val is None or not math.isfinite(val)) else format(val * scale, fmt_s)

            infer_s = f"{_fmt(dc['srv_infer_median_ms'], '.1f')}/{_fmt(dc['srv_infer_p95_ms'], '.1f')}"
            lines.append(
                f"| `{cname}` | {dc['n_frames']} | {dc['srv_det_rate_pct']:.1f}% | {infer_s} | "
                f"{_fmt(dc['gap8_allan_std_x_m'], '.2f', 100.0)} | {_fmt(dc['srv_allan_std_x_m'], '.2f', 100.0)} | "
                f"{_fmt(dc['diff_x_mean_m'], '+.3f')} | {_fmt(dc['diff_xy_mae_m'], '.3f')} | "
                f"{_fmt(dc['corr_x'], '.2f')} | {g_gl} | {s_gl} |"
            )

    if static_summary and static_table is not None:
        lines.extend(
            [
                "",
                "## 1. Part A Static Calibration Summary & Empirical $R_{\\text{loc}}, R_{\\text{srv}}$",
                "",
                f"- Spots: `{static_summary['n_spots']}`, Frames: `{static_summary['n_frames']}`",
                f"- GAP8 raw overall XY MAE: `{static_summary['gap8_overall_mae_xy_m']:.3f} m` | GAP8+KF: `{static_summary['gap8_kf_overall_mae_xy_m']:.3f} m`",
                f"- Server raw overall XY MAE: `{static_summary['srv_overall_mae_xy_m']:.3f} m` | Server+KF: `{static_summary['srv_kf_overall_mae_xy_m']:.3f} m`",
                f"- Server detection rate: `{static_summary['srv_det_rate_pct']:.1f}%`",
                f"- Server latency `T_infer`: median `{static_summary['srv_infer_median_ms']:.2f} ms`, P95 `{static_summary['srv_infer_p95_ms']:.2f} ms`",
                f"- Static jitter median std: GAP8 `({static_summary['gap8_median_std_x_m']*100:.2f}, {static_summary['gap8_median_std_y_m']*100:.2f}) cm` vs Server `({static_summary['srv_median_std_x_m']*100:.2f}, {static_summary['srv_median_std_y_m']*100:.2f}) cm`",
                f"- Empirical $R_{{\\text{{loc}}}}$ (Allan var x/y): `{static_summary['R_loc']['allan_var_x_m2']:.6f}` / `{static_summary['R_loc']['allan_var_y_m2']:.6f} m^2`",
                f"- Empirical $R_{{\\text{{srv}}}}$ (Allan var x/y): `{static_summary['R_srv']['allan_var_x_m2']:.6f}` / `{static_summary['R_srv']['allan_var_y_m2']:.6f} m^2`",
                "",
                "| Spot | N | GAP8 bias_x | GAP8 MAE | GAP8+KF MAE | GAP8 std_x | Srv det% | Srv bias_x | Srv MAE | Srv+KF MAE | Srv std_x | Infer med (ms) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in static_table.iterrows():
            lines.append(
                f"| `{r['spot_label']}` | {int(r['n_frames'])} | {r['gap8_bias_x_m']:+.3f} | {r['gap8_mae_xy_m']:.3f} | "
                f"{r['gap8_kf_mae_xy_m']:.3f} | {r['gap8_std_x_m']:.3f} | {r['srv_det_rate_pct']:.1f}% | "
                f"{r['srv_bias_x_m']:+.3f} | {r['srv_mae_xy_m']:.3f} | {r['srv_kf_mae_xy_m']:.3f} | "
                f"{r['srv_std_x_m']:.3f} | {r['srv_infer_median_ms']:.1f} |"
            )

    if glitch_by_clip:
        lines.extend(
            [
                "",
                "## 3. Glitch / Instability Rate (> 0.25 m / frame)",
                "",
                "| Clip | GAP8 raw % | GAP8+KF % | GAP8 max | Server raw % | Server+KF % | Server max |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for clip_name, gs in glitch_by_clip.items():
            g = gs["gap8"]
            gkf = gs["gap8_kf"]
            s = gs["server"]
            skf = gs["server_kf"]
            lines.append(
                f"| `{clip_name}` | {g['glitch_rate_pct']:.2f}% | {gkf['glitch_rate_pct']:.2f}% | {g['max_jump_m']:.3f} m | "
                f"{s['glitch_rate_pct']:.2f}% | {skf['glitch_rate_pct']:.2f}% | {s['max_jump_m']:.3f} m |"
            )

    if decoupling:
        q = decoupling["quadrants"]
        st = decoupling["stratified"]
        ov = decoupling["overall"]
        lines.extend(
            [
                "",
                "## 4. Error Decoupling & Stratified Accuracy",
                "",
                f"- Overall XY MAE: GAP8 `{ov['gap8_mae_m']:.3f} m` (`GAP8+KF {ov['gap8_kf_mae_m']:.3f} m`) -> Server `{ov['srv_mae_m']:.3f} m` (`Srv+KF {ov['srv_kf_mae_m']:.3f} m`, reduction `{ov['mae_reduction_pct']:+.1f}%`, det `{ov['srv_det_pct']:.1f}%`)",
                f"- Quadrant **GAP8 fails, Server succeeds**: `{q['gap8_fail_srv_ok_pct']:.1f}%` of all frames (`{q['gap8_fail_srv_ok_rate_among_gap8_fails_pct']:.1f}%` of GAP8 failures rescued)",
                f"- Quadrant Both succeed: `{q['both_ok_pct']:.1f}%` | Both fail: `{q['both_fail_pct']:.1f}%` | GAP8 succeeds, Server fails: `{q['gap8_ok_srv_fail_pct']:.1f}%`",
                "",
                "| Stratum | N | GAP8 raw (m) | GAP8+KF (m) | Server raw (m) | Server+KF (m) | Reduction | Srv det% |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for name, m in st.items():
            red_s = "N/A" if not math.isfinite(m["mae_reduction_pct"]) else f"{m['mae_reduction_pct']:+.1f}%"
            lines.append(
                f"| `{name}` | {m['n']} | {m['gap8_mae_m']:.3f} | {m['gap8_kf_mae_m']:.3f} | "
                f"{m['srv_mae_m']:.3f} | {m['srv_kf_mae_m']:.3f} | {red_s} | {m['srv_det_pct']:.1f}% |"
            )

    if wifi_summaries:
        lines.extend(
            [
                "",
                "## 5. Wi-Fi Link & Ping Telemetry",
                "",
                "| Session | IP | Ping med (ms) | Ping P95 (ms) | Loss % | RSSI mean (dBm) | RX rate (Mbps) | TX retries delta |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sname, ws in wifi_summaries.items():
            lines.append(
                f"| `{sname}` | `{ws.get('target_ip')}` | {ws.get('ping_median_ms')} | {ws.get('ping_p95_ms')} | "
                f"{ws.get('ping_loss_pct')} | {ws.get('signal_mean_dbm')} | {ws.get('rx_bitrate_mean_mbps')} | {ws.get('tx_retries_delta')} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_analysis(
    part_a_dir: Optional[Path] = None,
    part_b_dir: Optional[Path] = None,
    out_dir: Path = Path("results/report"),
    variant: str = "full",
    fail_thresh_m: float = 0.35,
    glitch_thresh_m: float = 0.25,
    naive_delay_ms: float = 100.0,
    data_dir: Optional[Path] = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    variant_tag = "full_160x160" if variant == "full" else "crop_160x96"

    static_table: Optional[pd.DataFrame] = None
    static_summary: Optional[dict[str, Any]] = None
    part_a_dfs: list[pd.DataFrame] = []
    wifi_summaries: dict[str, dict[str, Any]] = {}
    clip_csvs: list[Path] = []
    seen_csvs: set[Path] = set()

    def _add_clip_csvs(paths: list[Path]) -> None:
        for p in paths:
            rp = p.resolve()
            if rp not in seen_csvs:
                seen_csvs.add(rp)
                clip_csvs.append(p)

    if part_a_dir is not None and part_a_dir.exists():
        csvs_a = _find_unified_csvs(part_a_dir, variant_tag)
        if csvs_a:
            loaded_a = [pd.read_csv(p) for p in csvs_a]
            loaded_a = [d for d in loaded_a if not d.empty]
            if loaded_a:
                df_a = pd.concat(loaded_a, ignore_index=True)
                if df_a["gt_x"].notna().any():
                    part_a_dfs = loaded_a
                    static_table, static_summary = compute_static_table(df_a)
                    static_table.to_csv(out_dir / "static_table.csv", index=False)
                    plot_static_diagnostics(static_table, out_dir / "diag1_static_summary.png")
                    for p in csvs_a:
                        ws_file = p.parent / "wifi_summary.json"
                        if ws_file.exists():
                            wifi_summaries[p.parent.name] = json.loads(ws_file.read_text(encoding="utf-8"))
                else:
                    _add_clip_csvs(csvs_a)

    if part_b_dir is not None and part_b_dir.exists():
        _add_clip_csvs(_find_unified_csvs(part_b_dir, variant_tag))

    if data_dir is not None and data_dir.exists():
        _add_clip_csvs(_find_unified_csvs(data_dir, variant_tag))

    clip_dfs: list[pd.DataFrame] = []
    glitch_by_clip: dict[str, dict[str, Any]] = {}
    direct_by_clip: dict[str, dict[str, Any]] = {}

    for p in clip_csvs:
        dfc = pd.read_csv(p)
        if dfc.empty:
            continue
        clip_name = p.parent.name
        if clip_name in glitch_by_clip:
            clip_name = f"{p.parent.parent.name}_{p.parent.name}"
        clip_dfs.append(dfc)
        direct_by_clip[clip_name] = compute_direct_comparison(dfc)
        glitch_by_clip[clip_name] = compute_glitch_stats(dfc, jump_thresh_m=glitch_thresh_m)
        plot_dynamic_overlay(
            dfc,
            clip_name=f"{clip_name} ({variant_tag})",
            out_path=out_dir / f"diag2_dynamic_overlay_{clip_name}.png",
            naive_delay_s=naive_delay_ms / 1000.0,
        )
        plot_frame_montage(p.parent, dfc, out_dir / f"montage_{clip_name}.png")
        ws_file = p.parent / "wifi_summary.json"
        if ws_file.exists():
            wifi_summaries[clip_name] = json.loads(ws_file.read_text(encoding="utf-8"))
        plot_wifi_diagnostics(p.parent, out_dir / f"diag5_wifi_{clip_name}.png")

    if glitch_by_clip:
        plot_glitch_rates(glitch_by_clip, out_dir / "diag3_glitch_rate.png")
    elif part_a_dfs:
        df_a_all = pd.concat(part_a_dfs, ignore_index=True)
        glitch_by_clip["part_a_all"] = compute_glitch_stats(df_a_all, jump_thresh_m=glitch_thresh_m)
        plot_glitch_rates(glitch_by_clip, out_dir / "diag3_glitch_rate.png")

    all_dfs = clip_dfs if clip_dfs else part_a_dfs
    direct_overall: Optional[dict[str, Any]] = None
    if all_dfs:
        direct_overall = compute_direct_comparison(pd.concat(all_dfs, ignore_index=True))

    decoupling: Optional[dict[str, Any]] = None
    if all_dfs:
        df_comb = pd.concat(all_dfs, ignore_index=True)
        if df_comb["gt_x"].notna().any():
            decoupling = compute_error_decoupling(df_comb, fail_thresh_m=fail_thresh_m)
            plot_error_decoupling(df_comb, fail_thresh_m=fail_thresh_m, out_path=out_dir / "diag4_error_decoupling.png")

    overall_glitch = None
    if clip_dfs:
        overall_glitch = compute_glitch_stats(pd.concat(clip_dfs, ignore_index=True), jump_thresh_m=glitch_thresh_m)
    elif glitch_by_clip:
        overall_glitch = next(iter(glitch_by_clip.values()))

    gate = evaluate_go_no_go(
        static_summary=static_summary,
        decoupling=decoupling,
        glitch_stats=overall_glitch,
        direct_summary=direct_overall,
    )

    metrics_payload = {
        "variant": variant_tag,
        "direct_overall": direct_overall,
        "direct_by_clip": direct_by_clip,
        "static_summary": static_summary,
        "glitch_by_clip": glitch_by_clip,
        "overall_glitch": overall_glitch,
        "decoupling": decoupling,
        "gate": gate,
        "wifi_summaries": wifi_summaries,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    md = _format_markdown_report(
        variant_tag=variant_tag,
        static_table=static_table,
        static_summary=static_summary,
        glitch_by_clip=glitch_by_clip,
        decoupling=decoupling,
        gate=gate,
        wifi_summaries=wifi_summaries,
        direct_by_clip=direct_by_clip,
        direct_overall=direct_overall,
    )
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    print(f"[report] {gate['verdict']} -> {out_dir / 'report.md'}")
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=None, help="Root directory containing any captured sessions")
    parser.add_argument("--part-a-dir", default=None, help="Root directory containing Part A static sessions")
    parser.add_argument("--part-b-dir", default=None, help="Root directory containing Part B dynamic clip sessions")
    parser.add_argument("--out-dir", default=None, help="Output directory for report and diagnostic plots")
    parser.add_argument("--variant", choices=["full", "crop"], default="full", help="Which evaluated input variant to analyze")
    parser.add_argument("--fail-thresh", type=float, default=0.35, help="XY error threshold [m] defining frame failure")
    parser.add_argument("--glitch-thresh", type=float, default=0.25, help="Frame-to-frame jump threshold [m]")
    parser.add_argument("--naive-delay-ms", type=float, default=100.0, help="Naive ZOH delay overlay [ms]")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"results/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    run_analysis(
        part_a_dir=Path(args.part_a_dir) if args.part_a_dir else None,
        part_b_dir=Path(args.part_b_dir) if args.part_b_dir else None,
        out_dir=out_dir,
        variant=args.variant,
        fail_thresh_m=args.fail_thresh,
        glitch_thresh_m=args.glitch_thresh,
        naive_delay_ms=args.naive_delay_ms,
        data_dir=Path(args.data_dir) if args.data_dir else None,
    )


if __name__ == "__main__":
    main()
