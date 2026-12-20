"""Evaluation report writer: pure-SVG plots and a REPORT.md renderer.

Uses no plotting dependency (only the standard library) so the evaluation run
works in the minimal environment.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from typing import Any

import numpy as np

PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf")


def percentile_stats(values: list[float] | np.ndarray[Any, Any]) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "p50": round(float(np.percentile(arr, 50)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "p99": round(float(np.percentile(arr, 99)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "min": round(float(np.min(arr)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _text(x: float, y: float, content: str, **attrs: str) -> str:
    options: dict[str, str] = {
        "font_family": "Arial, sans-serif",
        "font_size": "11",
        "fill": "#222",
    }
    options.update(attrs)
    extra = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in options.items())
    return f'<text x="{x:.1f}" y="{y:.1f}" {extra}>{escape(content)}</text>'


def _scale(value: float, lo: float, hi: float, *, log: bool) -> float:
    if log:
        value = max(value, 1e-4)
        lo = max(lo, 1e-4)
        hi = max(hi, 1e-4)
        if hi <= lo:
            return 0.0
        return (math.log10(value) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    if hi <= lo:
        return 0.0
    return (value - lo) / (hi - lo)


def svg_xy_plot(
    title: str,
    x_label: str,
    y_label: str,
    series: list[dict[str, Any]],
    *,
    log_x: bool = False,
    log_y: bool = False,
    width: int = 680,
    height: int = 440,
) -> str:
    left, right, top, bottom = 70, 20, 45, 55
    pw = width - left - right
    ph = height - top - bottom
    x_lo, x_hi = (1e-4, 1.0) if log_x else (0.0, 1.0)
    y_lo, y_hi = (1e-4, 1.0) if log_y else (0.0, 1.0)

    def px(x: float) -> float:
        return left + _scale(x, x_lo, x_hi, log=log_x) * pw

    def py(y: float) -> float:
        return top + (1.0 - _scale(y, y_lo, y_hi, log=log_y)) * ph

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        _text(width / 2, 24, title, text_anchor="middle", font_size="15", font_weight="bold"),
    ]
    x_ticks = (1e-4, 1e-3, 1e-2, 1e-1, 1.0) if log_x else (0.0, 0.25, 0.5, 0.75, 1.0)
    y_ticks = (1e-4, 1e-3, 1e-2, 1e-1, 1.0) if log_y else (0.0, 0.25, 0.5, 0.75, 1.0)
    for tick in x_ticks:
        x = px(tick)
        parts.append(
            f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + ph}" '
            f'stroke="#e6e6e6" stroke-width="1"/>'
        )
        label = f"{tick:g}" if not log_x else f"{tick:.0e}"
        parts.append(_text(x, top + ph + 16, label, text_anchor="middle", font_size="10"))
    for tick in y_ticks:
        y = py(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" '
            f'stroke="#e6e6e6" stroke-width="1"/>'
        )
        label = f"{tick:g}" if not log_y else f"{tick:.0e}"
        parts.append(_text(left - 8, y + 4, label, text_anchor="end", font_size="10"))
    parts.append(
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" '
        f'stroke="#444" stroke-width="1"/>'
    )
    parts.append(_text(left + pw / 2, height - 12, x_label, text_anchor="middle"))
    parts.append(
        f'<text x="16" y="{top + ph / 2:.1f}" font-family="Arial, sans-serif" font-size="11" '
        f'fill="#222" text-anchor="middle" transform="rotate(-90 16 {top + ph / 2:.1f})">'
        f"{y_label}</text>"
    )
    for index, item in enumerate(series):
        points = item.get("points", [])
        if not points:
            continue
        coords = " ".join(f"{px(float(x)):.1f},{py(float(y)):.1f}" for x, y in points)
        color = item.get("color", PALETTE[index % len(PALETTE)])
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        lx = left + 10 + index * 150
        parts.append(
            f'<line x1="{lx}" y1="{top - 12}" x2="{lx + 22}" y2="{top - 12}" '
            f'stroke="{color}" stroke-width="2"/>'
        )
        parts.append(_text(lx + 28, top - 8, str(item.get("name", "")), font_size="10"))
    parts.append("</svg>")
    return "\n".join(parts)


def score_histogram_svg(
    genuine: list[float],
    impostor: list[float],
    threshold: float,
    *,
    title: str = "Score histogram: genuine vs impostor (test pairs)",
    width: int = 680,
    height: int = 400,
    bins: int = 40,
) -> str:
    left, right, top, bottom = 60, 20, 45, 50
    pw, ph = width - left - right, height - top - bottom
    edges = np.linspace(-0.2, 1.0, bins + 1)
    g_hist, _ = np.histogram(np.asarray(genuine, dtype=float), bins=edges)
    i_hist, _ = np.histogram(np.asarray(impostor, dtype=float), bins=edges)
    y_max = float(max(g_hist.max(initial=1), i_hist.max(initial=1)))

    def px(x: float) -> float:
        return left + (x + 0.2) / 1.2 * pw

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        _text(width / 2, 24, title, text_anchor="middle", font_size="15", font_weight="bold"),
    ]
    bar_w = pw / bins
    for index in range(bins):
        for hist, color in ((i_hist, "#d62728"), (g_hist, "#1f77b4")):
            h = (float(hist[index]) / y_max) * ph if y_max > 0 else 0.0
            x = left + index * bar_w
            parts.append(
                f'<rect x="{x:.1f}" y="{top + ph - h:.1f}" width="{max(bar_w - 1, 1):.1f}" '
                f'height="{h:.1f}" fill="{color}" fill-opacity="0.55"/>'
            )
    tx = px(threshold)
    parts.append(
        f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{top + ph}" '
        f'stroke="#111" stroke-width="2" stroke-dasharray="5,4"/>'
    )
    parts.append(_text(tx + 5, top + 14, f"threshold {threshold:.3f}", font_size="10"))
    for tick in (-0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x = px(tick)
        parts.append(_text(x, top + ph + 16, f"{tick:.1f}", text_anchor="middle", font_size="10"))
    parts.append(
        f'<rect x="{left}" y="{top}" width="{pw}" height="{ph}" fill="none" '
        f'stroke="#444" stroke-width="1"/>'
    )
    parts.append(_text(left + pw / 2, height - 10, "Cosine similarity", text_anchor="middle"))
    parts.append(
        f'<line x1="{left + 10}" y1="{top - 12}" x2="{left + 32}" y2="{top - 12}" '
        f'stroke="#1f77b4" stroke-width="3"/>'
    )
    parts.append(_text(left + 38, top - 8, "genuine", font_size="10"))
    parts.append(
        f'<line x1="{left + 110}" y1="{top - 12}" x2="{left + 132}" y2="{top - 12}" '
        f'stroke="#d62728" stroke-width="3"/>'
    )
    parts.append(_text(left + 138, top - 8, "impostor", font_size="10"))
    parts.append("</svg>")
    return "\n".join(parts)


def latency_bars_svg(latency: dict[str, dict[str, Any]], *, width: int = 680) -> str:
    stages = [name for name in ("detect_ms", "quality_ms", "align_ms", "embed_ms", "total_ms")]
    stages = [s for s in stages if latency.get(s, {}).get("n", 0) > 0]
    row_h, top, left = 34, 55, 110
    height = top + row_h * max(len(stages), 1) + 40
    right = 30
    plot_w = width - left - right
    max_val = max(
        [float(latency[s].get("p99", latency[s].get("p95", 0.0))) for s in stages] + [1.0]
    )
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        _text(
            width / 2,
            24,
            "Stage latency on evaluation images (ms)",
            text_anchor="middle",
            font_size="15",
            font_weight="bold",
        ),
    ]
    for index, stage in enumerate(stages):
        y = top + index * row_h
        parts.append(_text(left - 10, y + 15, stage.replace("_ms", ""), text_anchor="end"))
        for j, (metric, color) in enumerate(
            (("p50", "#9ecae1"), ("p95", "#3182bd"), ("p99", "#08519c"))
        ):
            value = float(latency[stage].get(metric, 0.0))
            bar_len = value / max_val * plot_w
            bar_y = y + j * 9
            parts.append(
                f'<rect x="{left}" y="{bar_y}" width="{max(bar_len, 0.5):.1f}" height="8" '
                f'fill="{color}"/>'
            )
            parts.append(
                _text(left + bar_len + 4, bar_y + 7, f"{metric} {value:.1f}", font_size="8")
            )
    parts.append(_text(width / 2, height - 12, "milliseconds", text_anchor="middle"))
    parts.append("</svg>")
    return "\n".join(parts)


def write_plots(
    out_dir: str | Path,
    *,
    roc_points: list[dict[str, float]],
    roc_points_all: list[dict[str, float]] | None,
    genuine_scores: list[float],
    impostor_scores: list[float],
    threshold: float,
    latency: dict[str, dict[str, Any]],
) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tpr_series = [{"name": "quality-passing", "points": [(p["fmr"], p["tpr"]) for p in roc_points]}]
    det_series = [
        {"name": "quality-passing", "points": [(p["fmr"], p["fnmr"]) for p in roc_points]}
    ]
    if roc_points_all:
        tpr_series.append(
            {
                "name": "all pairs (failures=fail)",
                "points": [(p["fmr"], p["tpr"]) for p in roc_points_all],
                "color": PALETTE[1],
            }
        )
        det_series.append(
            {
                "name": "all pairs (failures=fail)",
                "points": [(p["fmr"], p["fnmr"]) for p in roc_points_all],
                "color": PALETTE[1],
            }
        )
    files = {
        "roc.svg": svg_xy_plot(
            "ROC curve (test pairs)",
            "False match rate (FMR)",
            "True match rate (1 - FNMR)",
            tpr_series,
        ),
        "det.svg": svg_xy_plot(
            "DET curve (test pairs)",
            "False match rate (FMR)",
            "False non-match rate (FNMR)",
            det_series,
            log_x=True,
            log_y=True,
        ),
        "score_histogram.svg": score_histogram_svg(genuine_scores, impostor_scores, threshold),
        "latency_bars.svg": latency_bars_svg(latency),
    }
    for name, content in files.items():
        (out / name).write_text(content, encoding="utf-8")
    return {name: name for name in files}


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _ci(ci: Any, digits: int = 2) -> str:
    if not ci or len(ci) != 2:
        return "n/a"
    return f"[{100.0 * float(ci[0]):.{digits}f}%, {100.0 * float(ci[1]):.{digits}f}%]"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.{digits}f}"


def render_report(metrics: dict[str, Any]) -> str:
    meta = metrics["run_metadata"]
    lines: list[str] = []
    add = lines.append
    add(f"# Evaluation Report — {metrics['dataset']}")
    add("")
    add(
        f"Run ID: `{metrics['run_id']}` · Date: {meta['created_at']} · Evidence label: **{metrics['evidence_label']}**"  # noqa: E501
    )
    add("")
    add(f"> **Verdict:** {metrics['verdict']}")
    add("")
    add("## 1. Run metadata")
    add("")
    add("| Item | Value |")
    add("|---|---|")
    add(f"| Git commit | `{meta['git_commit']}` |")
    add(f"| Config hash | `{meta['config_hash']}` |")
    add(f"| Dataset | {metrics['dataset']} |")
    add(f"| Images processed | {metrics['detection']['overall']['images']} |")
    add(f"| Identities | {metrics['detection']['overall']['identities']} |")
    add(f"| Subset | {metrics.get('subset_note', 'full dataset')} |")
    add(f"| Model versions | {meta['model_versions']} |")
    add(f"| Split hash (seed {meta['seed']}) | `{meta['split_hash']}` |")
    add(
        f"| Pair file hashes | val `{meta['pair_hashes'].get('val', 'n/a')}` · test `{meta['pair_hashes'].get('test', 'n/a')}` |"  # noqa: E501
    )
    add(
        f"| Hardware | {meta['hardware']['cpu_model']} ({meta['hardware'].get('cpu_count')} logical), {meta['hardware'].get('ram_gb')} GB RAM, Python {meta['hardware']['python']} |"  # noqa: E501
    )
    add(
        f"| Extraction | {metrics['resources']['extraction']['wall_seconds']} s, {metrics['resources']['extraction']['workers']} workers, ORT threads/worker {metrics['resources']['extraction']['ort_threads']} |"  # noqa: E501
    )
    add(
        f"| Threshold | calibrated on validation only at FMR={metrics['calibration']['target_fmr']:g}; calibration_id `{metrics['calibration']['calibration_id']}` |"  # noqa: E501
    )
    add(
        f"| Calibration margin | {metrics['calibration']['margin']} (max validation uncertain rate {metrics['calibration']['max_uncertain_rate']}) |"  # noqa: E501
    )
    add("")
    add("## 2. Gate table")
    add("")
    add("| Gate | Target | Measured | Status |")
    add("|---|---|---|---|")
    for gate in metrics["gates"]:
        add(f"| {gate['name']} | {gate['target']} | {gate['measured']} | **{gate['status']}** |")
    add("")
    add("## 3. Detection and quality-gate stats")
    add("")
    add(
        "| Split | Images | Faces found | No face / decode error | Detection failure rate | Insufficient quality | Low quality | Usable | Quality-passing |"  # noqa: E501
    )
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split in ("all", "train", "val", "test"):
        row = metrics["detection"]["by_split"].get(split)
        if not row:
            continue
        add(
            f"| {split} | {row['images']} | {row['faces_detected']} | {row['no_face'] + row['decode_error']} | "  # noqa: E501
            f"{_pct(row['detection_failure_rate'])} | {_pct(row['insufficient_quality_rate'])} | "
            f"{_pct(row['low_quality_rate'])} | {_pct(row['usable_rate'])} | {_pct(row['quality_passing_rate'])} |"  # noqa: E501
        )
    add("")
    add(
        "Detection failures (no face found or decode error) are kept in the pair lists. In the "
        "**all pairs** view they count as non-match / insufficient quality; the **quality-passing** "  # noqa: E501
        "view keeps only pairs where both images passed the quality gate."
    )
    add("")
    add("## 4. Verification and open-set results")
    add("")
    add("### 4.1 Verification (identity-disjoint test pairs, thresholds fitted on validation)")
    add("")
    add(
        "| Target FMR | Val threshold | View | Genuine pairs | Impostor pairs | FNMR (95% CI) | FMR (95% CI) |"  # noqa: E501
    )
    add("|---|---:|---|---:|---:|---|---|")
    for target in ("1e-2", "1e-3", "1e-4"):
        block = metrics["verification"]["targets"].get(target)
        if not block:
            continue
        for view in ("all_pairs", "quality_passing"):
            v = block[view]
            label = (
                "all pairs (failures count as fail)"
                if view == "all_pairs"
                else "quality-passing only"
            )
            add(
                f"| {target} | {block['threshold']:.6f} | {label} | {v['n_genuine_pairs']} | "
                f"{v['n_impostor_pairs']} | {_pct(v['fnmr'])} {_ci(v['fnmr_ci'])} | "
                f"{_pct(v['fmr'])} {_ci(v['fmr_ci'])} |"
            )
    add("")
    add(
        f"Pair counts: val {metrics['verification']['pair_counts']['val']} · test "
        f"{metrics['verification']['pair_counts']['test']}. "
        f"Missing/failed images in test pairs: genuine {metrics['verification']['missing_pairs']['genuine']}, "  # noqa: E501
        f"impostor {metrics['verification']['missing_pairs']['impostor']}."
    )
    add("")
    add("ROC summary (test pairs, threshold fitted on test scores; indicative only):")
    add("")
    add("| View | FNMR @ FMR=1e-2 | FNMR @ FMR=1e-3 | FNMR @ FMR=1e-4 |")
    add("|---|---:|---:|---:|")
    for view, label in (("quality_passing", "quality-passing only"), ("all_pairs", "all pairs")):
        r = metrics["verification"]["roc"][view]
        add(
            f"| {label} | {_pct(r['fnmr_at_fmr']['1e-2'])} | {_pct(r['fnmr_at_fmr']['1e-3'])} | "
            f"{_pct(r['fnmr_at_fmr']['1e-4'])} |"
        )
    add("")
    add("### 4.2 Open-set (quality-passing test probes, gallery = 80% of test identities)")
    add("")
    os_ = metrics["open_set"]
    add(
        f"- Gallery identities: {os_['gallery_identities']} · known probes: {os_['known_probes']} · unknown probes: {os_['unknown_probes']}"  # noqa: E501
    )
    add(f"- Rank-1: {_pct(os_['rank']['rank_1'])} · Rank-5: {_pct(os_['rank']['rank_5'])}")
    add(
        f"- Unknown-probe false-accept rate at the frozen threshold: "
        f"{_pct(os_['unknown_false_accept_rate_at_threshold'])} "
        f"({os_['unknown_false_accept_count']}/{os_['unknown_probes']})"
    )
    add(
        "- DIR@FAR (top-1 identity must be correct): "
        + ", ".join(f"{name}: {_pct(value['dir'])}" for name, value in os_["dir_at_far"].items())
    )
    add("")
    add("## 5. Decision-level stats (open-set probes through the 1:N policy)")
    add("")
    d = metrics["decisions"]
    add("| Outcome | Count | Proportion |")
    add("|---|---:|---:|")
    for outcome in ("match", "no_match", "uncertain", "insufficient_quality"):
        add(
            f"| {outcome} | {d['outcome_proportions']['counts'][outcome]} | "
            f"{_pct(d['outcome_proportions']['proportions'][outcome])} |"
        )
    add("")
    add(
        f"Match precision: {_pct(d['match_precision']['precision'])} "
        f"({d['match_precision']['correct_matches']}/{d['match_precision']['matches']} matches correct). "  # noqa: E501
        f"Reason codes: {d['reason_codes']}."
    )
    add("")
    add("## 6. Robustness and fairness slices")
    add("")
    add("### 6.1 Robustness (synthetic degradations on test images)")
    add("")
    add(
        "Robustness uses the test split's images and the same test pair list. "
        "`at clean threshold` uses the frozen validation threshold; `slice-calibrated` fits a "
        "threshold on the degraded slice itself and is indicative only. Quality rejection counts "
        "no-face and insufficient-quality images."
    )
    add("")
    add(
        "| Slice | Images | Detection failure | Quality rejection | FNMR at clean threshold (95% CI) | FMR at clean threshold | Slice-calibrated FNMR@FMR=1e-3 |"  # noqa: E501
    )
    add("|---|---:|---:|---:|---|---:|---:|")
    for name, s in metrics["robustness"].get("slices", {}).items():
        at = s["at_clean_threshold"]
        add(
            f"| {name} | {s['n_images']} | {_pct(s['detection_failure_rate'])} | "
            f"{_pct(s['quality_rejection_rate'])} | "
            f"{_pct(at['fnmr'])} {_ci(at['fnmr_ci'])} | {_pct(at['fmr'])} | "
            f"{_pct(s['slice_calibrated']['fnmr_at_fmr_1e-3'])} |"
        )
    add("")
    weak = metrics["robustness"].get("weak_slices", [])
    add(
        f"Weak slices flagged (>1.5x clean overall FNMR/FMR or >1.5x clean rejection rate): "
        f"{', '.join(weak) if weak else 'none'}."
    )
    add("")
    add("### 6.2 Fairness (CelebA attribute groups, evaluation only)")
    add("")
    fair = metrics.get("fairness") or {}
    if fair.get("attributes"):
        add(
            f"Slice rule: pair grouped by image A's attribute label. Overall at threshold: "
            f"FNMR {_pct(fair['overall']['fnmr'])}, FMR {_pct(fair['overall']['fmr'])}. "
            f"{fair['note']}"
        )
        add("")
        add("| Attribute | Group | Genuine pairs | FNMR | Impostor pairs | FMR | Flag |")
        add("|---|---|---:|---:|---:|---:|---|")
        for attr, groups in fair["attributes"].items():
            for group in ("positive", "negative"):
                g = groups[group]
                flags: list[str] = []
                if g["flag_fnmr"]:
                    flags.append("FNMR >1.5x overall")
                if g["flag_fmr"]:
                    flags.append("FMR >1.5x overall")
                add(
                    f"| {attr} | {group} | {g['n_genuine_pairs']} | {_pct(g['fnmr'])} | "
                    f"{g['n_impostor_pairs']} | {_pct(g['fmr'])} | {', '.join(flags) if flags else '—'} |"  # noqa: E501
                )
        add("")
        flagged = fair.get("flagged", [])
        add(
            f"Flagged weak groups (indicative only, coarse labels, small N): "
            f"{flagged if flagged else 'none'}"
        )
    else:
        add("Fairness slices not computed (attribute annotations not provided).")
    add("")
    add("## 7. Latency and resources")
    add("")
    add("| Stage | n | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) |")
    add("|---|---:|---:|---:|---:|---:|")
    for stage in ("detect_ms", "quality_ms", "align_ms", "embed_ms", "total_ms"):
        st = metrics["latency"].get(stage, {})
        if not st.get("n", 0):
            continue
        add(
            f"| {stage.replace('_ms', '')} | {st['n']} | {st['p50']} | {st['p95']} | "
            f"{st['p99']} | {st['mean']} |"
        )
    add("")
    res = metrics["resources"]
    add(
        f"- Peak RSS: main {res['rss_mb_main']} MB, child workers {res['rss_mb_children']} MB "
        f"(gate uses the larger)."
    )
    add(f"- Model files on disk: {res['model_size_mb']} MB (FP32 ONNX).")
    add(
        f"- Clean extraction throughput: {res['extraction']['images_per_second']} images/s "
        f"({res['extraction']['wall_seconds']} s for {res['extraction']['images_processed']} images; "  # noqa: E501
        f"includes disk I/O and CPU contention from {res['extraction']['workers']} workers; "
        f"capacity estimate excludes tracking/DB/network)."
    )
    add("")
    add("## 8. Error analysis and caveats")
    add("")
    err = metrics["error_analysis"]
    add(
        f"- False matches at frozen threshold: {err['false_matches_total']}; "
        f"false non-matches: {err['false_non_matches_total']}."
    )
    add(
        f"- Top-50 lists are in `error_analysis.json` (pairs only; no images or embeddings). "
        f"Cause counts across false pairs: {err['categories']}."
    )
    add("")
    add("Caveats:")
    add("")
    for item in metrics["caveats"]:
        add(f"- {item}")
    add("")
    add("## 9. Plain-language verdict")
    add("")
    add(metrics["verdict_long"])
    add("")
    add("Still unproven:")
    add("")
    for item in metrics["unproven"]:
        add(f"- {item}")
    add("")
    add("## NEXT ACTIONS FOR USER")
    add("")
    for index, item in enumerate(metrics["next_actions"], start=1):
        add(f"{index}. {item}")
    add("")
    return "\n".join(lines)
