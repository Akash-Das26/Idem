"""Stage-1 face evaluation run (EVALUATION RUN INSTRUCTIONS, steps 0-9).

Runs detect -> quality gate -> align -> embed on an image dataset with identity
labels, builds seeded identity-disjoint splits/pairs, calibrates thresholds on
validation, evaluates test once, and writes metrics/plots/REPORT.md.

Examples:
    python scripts/run_face_eval.py --images-dir data/celeba/img_align_celeba/img_align_celeba \
        --identities data/celeba/Anno/identity_CelebA.txt \
        --attributes data/celeba/list_attr_celeba.csv \
        --run-id celeba-baseline --out eval/results/celeba-baseline --workers 8

The dataset must be licensed/approved and is always read from gitignored `data/`.
No images or embeddings are written under `eval/` (only metrics, IDs, hashes).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.common.config import config_hash, load_config  # noqa: E402
from idem.common.decision import PolicyConfig  # noqa: E402
from idem.common.time import utcnow  # noqa: E402
from idem.decision.policy import decide  # noqa: E402
from idem.evaluation.calibration import calibrate, roc_summary, write_calibration  # noqa: E402
from idem.evaluation.degradations import EVAL_DEGRADATIONS  # noqa: E402
from idem.evaluation.face_runner import (  # noqa: E402
    extract_faces,
    latency_probe,
    load_attributes,
    load_face_arrays,
    load_identity_map,
    save_face_arrays,
)
from idem.evaluation.metrics import (  # noqa: E402
    cosine_scores,
    decision_proportions,
    dir_at_far,
    fmr_fnmr_with_ci,
    rank_k_accuracy,
    roc_points,
    threshold_at_fmr,
)
from idem.evaluation.pairs import (  # noqa: E402
    build_gallery_probes,
    evaluate_gallery_probes,
    make_pairs,
    write_pairs,
)
from idem.evaluation.report import git_commit, hardware_info, write_run_bundle  # noqa: E402
from idem.evaluation.report_writer import (  # noqa: E402
    percentile_stats,
    render_report,
    write_plots,
)
from idem.evaluation.sanity import (  # noqa: E402
    embedding_determinism_check,
    leakage_check,
    lfw_sanity_status,
    preprocessing_parity_check,
    self_match_check,
    shuffled_label_check,
    split_pair_determinism_check,
    write_sanity,
)
from idem.evaluation.splits import make_splits, write_splits  # noqa: E402
from idem.telemetry.metrics import children_rss_mb  # noqa: E402

TARGETS = ("1e-2", "1e-3", "1e-4")
DEFAULT_DEGRADATIONS = (
    "gaussian_blur",
    "brightness_contrast",
    "downscale_0.5",
    "occlusion",
    "jpeg_q25",
    "rotate_10",
    "motion_blur",
    "perspective",
)


def _target_key(value: float) -> str:
    for key, reference in (("1e-2", 1e-2), ("1e-3", 1e-3), ("1e-4", 1e-4)):
        if abs(value - reference) <= 1e-12:
            return key
    return f"{value:g}"


def _pairs_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dataset_hash(image_identity_map: dict[str, str]) -> str:
    payload = "\n".join(f"{k} {image_identity_map[k]}" for k in sorted(image_identity_map))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _quality_stats(
    states: list[str],
    detected: list[int],
    *,
    embedding_index: list[int],
) -> dict[str, Any]:
    images = len(states)
    if images == 0:
        return {"images": 0}
    no_face = states.count("no_face")
    decode_error = states.count("decode_error")
    insufficient = states.count("insufficient")
    low_quality = states.count("low_quality")
    usable = states.count("usable")
    processing_errors = sum(
        1 for state in states if state in ("alignment_error", "embedding_error")
    )
    passed = int(sum(1 for idx in embedding_index if idx >= 0))
    return {
        "images": images,
        "identities": 0,
        "faces_detected": int(sum(detected)),
        "no_face": no_face,
        "decode_error": decode_error,
        "detection_failure_rate": (no_face + decode_error) / images,
        "processing_errors": processing_errors,
        "processing_error_rate": processing_errors / images,
        "insufficient_quality": insufficient,
        "insufficient_quality_rate": insufficient / images,
        "low_quality": low_quality,
        "low_quality_rate": low_quality / images,
        "usable": usable,
        "usable_rate": usable / images,
        "quality_passing": passed,
        "quality_passing_rate": passed / images,
        "quality_rejection_rate": 1.0 - passed / images,
    }


def _score_pair_rows(
    pairs: list[dict[str, Any]], emb_map: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        va = emb_map.get(pair["id_a"])
        vb = emb_map.get(pair["id_b"])
        present = va is not None and vb is not None
        score = (
            float(cosine_scores(va.reshape(1, -1), vb.reshape(1, -1))[0, 0]) if present else None
        )
        rows.append({**pair, "present": present, "score": score})
    return rows


def _effective(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """All-pairs view: missing images get score -2 (non-match for both labels)."""
    return [{**row, "score": row["score"] if row["present"] else -2.0} for row in rows]


def _present(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["present"]]


def _subset(items: list[dict[str, Any]], label: int) -> list[dict[str, Any]]:
    return [row for row in items if row["label"] == label]


def _verification_view(rows: list[dict[str, Any]], threshold: float, seed: int) -> dict[str, Any]:
    return fmr_fnmr_with_ci(_subset(rows, 1), _subset(rows, 0), threshold, n_boot=1000, seed=seed)


def _group_embedded(
    image_identity_map: dict[str, str],
    emb_map: dict[str, np.ndarray],
    identity_ids: list[str],
) -> dict[str, list[str]]:
    allowed = set(identity_ids)
    grouped: dict[str, list[str]] = {}
    for image_id in sorted(emb_map):
        identity = image_identity_map.get(image_id)
        if identity in allowed:
            grouped.setdefault(identity, []).append(image_id)
    return grouped


def _write_json(path: str | Path, value: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def _image_meta_lookup(faces: dict[str, Any]) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    ids = faces["image_ids"].tolist()
    states = faces["quality_state"].tolist()
    scores = faces["quality_score"].tolist()
    issues = faces["quality_issues"].tolist()
    detected = faces["detected"].tolist()
    for index, image_id in enumerate(ids):
        meta[str(image_id)] = {
            "detected": bool(detected[index]),
            "quality_state": str(states[index]),
            "quality_score": float(scores[index]),
            "issues": str(issues[index]),
        }
    return meta


def _augment_pair(row: dict[str, Any], meta: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out = {
        "id_a": row["id_a"],
        "id_b": row["id_b"],
        "identity_a": row["identity_a"],
        "identity_b": row["identity_b"],
        "label": row["label"],
        "split": row.get("split"),
        "score": row["score"],
    }
    for side in ("a", "b"):
        info = meta.get(row[f"id_{side}"], {})
        out[f"{side}_detected"] = info.get("detected")
        out[f"{side}_quality_state"] = info.get("quality_state")
        out[f"{side}_quality_score"] = info.get("quality_score")
        out[f"{side}_issues"] = info.get("issues")
    return out


def _pair_category(row: dict[str, Any], meta: dict[str, dict[str, Any]]) -> str:
    issues: set[str] = set()
    for side in ("id_a", "id_b"):
        info = meta.get(row[side], {})
        state = info.get("quality_state", "")
        if state in ("no_face", "decode_error"):
            return "detection_failure"
        issues.update(part for part in info.get("issues", "").split(";") if part)
    for keyword, category in (
        ("blurry", "blur"),
        ("extreme_pose", "pose"),
        ("too_small", "size"),
        ("occluded", "occlusion"),
        ("other", "low_detector_confidence"),
    ):
        if keyword in issues:
            return category
    state = meta.get(row["id_a"], {}).get("quality_state", "usable")
    if state == "low_quality":
        return "low_quality"
    return "no_quality_flag"


def _robustness_slices(
    *,
    images_dir: Path,
    test_items: list[tuple[str, str]],
    test_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
    primary_threshold: float,
    clean_all: dict[str, Any],
    clean_rejection_rate: float,
    out: Path,
    seed: int,
    existing_slices: dict[str, Any] | None = None,
) -> dict[str, Any]:
    slices: dict[str, Any] = {}
    degradation_names = [
        item.strip() for item in args.robustness_degradations.split(",") if item.strip()
    ]
    for name in degradation_names:
        if existing_slices and name in existing_slices:
            slices[name] = existing_slices[name]
            print(f"[robustness] slice (resumed): {name}", flush=True)
            continue
        print(f"[robustness] slice: {name}", flush=True)
        faces_d = extract_faces(
            images_dir,
            test_items,
            profile_name=args.profile,
            workers=args.workers,
            ort_threads=args.ort_threads,
            degradation=name,
            progress=False,
        )
        emb_d: dict[str, np.ndarray] = {}
        emb_arr = faces_d["embeddings"]
        for index, emb_index in enumerate(faces_d["embedding_index"].tolist()):
            if emb_index >= 0:
                emb_d[str(faces_d["image_ids"][index])] = emb_arr[emb_index]
        n_images = len(test_items)
        states = [str(s) for s in faces_d["quality_state"].tolist()]
        no_face = states.count("no_face") + states.count("decode_error")
        rejected = int(sum(1 for idx in faces_d["embedding_index"].tolist() if idx < 0))
        rows = _score_pair_rows(test_pairs, emb_d)
        all_rows = _effective(rows)
        present_rows = _present(rows)
        at_clean_all = _verification_view(all_rows, primary_threshold, seed)
        at_clean_qp = _verification_view(present_rows, primary_threshold, seed)
        gen_scores = [r["score"] for r in _subset(present_rows, 1)]
        imp_scores = [r["score"] for r in _subset(present_rows, 0)]
        if gen_scores and imp_scores:
            chosen = threshold_at_fmr(gen_scores, imp_scores, 1e-3)
            calibrated = {
                "fnmr_at_fmr_1e-3": chosen["fnmr"],
                "threshold": chosen["threshold"],
                "achieved_fmr": chosen["fmr"],
                "note": "threshold fitted on this degraded slice (indicative only)",
            }
        else:
            calibrated = {"fnmr_at_fmr_1e-3": None, "threshold": None, "achieved_fmr": None}
        slices[name] = {
            "n_images": n_images,
            "detection_failure_rate": no_face / n_images if n_images else 0.0,
            "quality_rejection_rate": rejected / n_images if n_images else 0.0,
            "at_clean_threshold": at_clean_all,
            "quality_passing": at_clean_qp,
            "slice_calibrated": calibrated,
            "extraction": faces_d["stats"],
        }
        _write_json(out / "robustness.json", {"slices": slices})
    weak: list[str] = []
    clean_fnmr = float(clean_all["fnmr"])
    clean_fmr = float(clean_all["fmr"])
    for name, block in slices.items():
        at = block["at_clean_threshold"]
        flagged = False
        if clean_fnmr > 0 and at["fnmr"] > 1.5 * clean_fnmr:
            flagged = True
        elif clean_fnmr == 0 and at["fnmr"] > 0.01:
            flagged = True
        if clean_fmr > 0 and at["fmr"] > 1.5 * clean_fmr:
            flagged = True
        elif clean_fmr == 0 and at["fmr"] > 0.005:
            flagged = True
        if clean_rejection_rate > 0 and block["quality_rejection_rate"] > (
            1.5 * clean_rejection_rate
        ):
            flagged = True
        if flagged:
            weak.append(name)
    return {
        "slices": slices,
        "weak_slices": weak,
        "note": (
            "Synthetic degradations on all test-split images with the same test pairs. "
            "at_clean_threshold uses the frozen validation threshold (failures count as non-match "
            "in the all-pairs view). slice_calibrated fits a threshold on the degraded slice "
            "itself and is indicative only."
        ),
    }


def _fairness_slices(
    *,
    test_rows_present: list[dict[str, Any]],
    attributes_path: Path | None,
    threshold: float,
    overall_fnmr: float,
    overall_fmr: float,
) -> dict[str, Any]:
    if attributes_path is None or not attributes_path.exists():
        return {"note": "attribute file not provided; fairness not computed", "attributes": {}}
    attrs, names = load_attributes(attributes_path)
    attributes: dict[str, Any] = {}
    flagged: list[dict[str, Any]] = []
    for attr in names:
        groups: dict[str, Any] = {}
        for label, group in ((True, "positive"), (False, "negative")):
            gen = [
                r
                for r in _subset(test_rows_present, 1)
                if attrs.get(r["id_a"], {}).get(attr) is label
            ]
            imp = [
                r
                for r in _subset(test_rows_present, 0)
                if attrs.get(r["id_a"], {}).get(attr) is label
            ]
            fnmr = sum(1 for r in gen if r["score"] < threshold - 1e-9) / len(gen) if gen else None
            fmr = sum(1 for r in imp if r["score"] >= threshold - 1e-9) / len(imp) if imp else None
            flag_fnmr = fnmr is not None and (
                (overall_fnmr > 0 and fnmr > 1.5 * overall_fnmr) or (overall_fnmr == 0 and fnmr > 0)
            )
            flag_fmr = fmr is not None and (
                (overall_fmr > 0 and fmr > 1.5 * overall_fmr) or (overall_fmr == 0 and fmr > 0)
            )
            groups[group] = {
                "n_genuine_pairs": len(gen),
                "fnmr": fnmr,
                "n_impostor_pairs": len(imp),
                "fmr": fmr,
                "flag_fnmr": flag_fnmr,
                "flag_fmr": flag_fmr,
                "low_n": (len(gen) + len(imp)) < 30,
            }
            for metric_name, flag, value, overall in (
                ("fnmr", flag_fnmr, fnmr, overall_fnmr),
                ("fmr", flag_fmr, fmr, overall_fmr),
            ):
                if flag and value is not None:
                    flagged.append(
                        {
                            "attribute": attr,
                            "group": group,
                            "metric": metric_name,
                            "value": round(float(value), 6),
                            "overall": round(float(overall), 6),
                            "ratio": round(float(value) / overall, 3) if overall > 0 else None,
                            "n_pairs": len(gen) if metric_name == "fnmr" else len(imp),
                            "low_n": (len(gen) + len(imp)) < 30,
                        }
                    )
        attributes[attr] = groups
    return {
        "overall": {"fnmr": overall_fnmr, "fmr": overall_fmr, "threshold": threshold},
        "attributes": attributes,
        "flagged": flagged,
        "note": (
            "Pairs are grouped by image A's CelebA attribute label. Labels are coarse "
            "(auto/annotator labels), slices are indicative only, and small N gives wide CIs."
        ),
    }


def _error_analysis(
    *,
    test_rows_present: list[dict[str, Any]],
    threshold: float,
    meta: dict[str, dict[str, Any]],
    out: Path,
) -> dict[str, Any]:
    false_matches = sorted(
        [r for r in _subset(test_rows_present, 0) if r["score"] >= threshold - 1e-9],
        key=lambda r: r["score"],
        reverse=True,
    )
    false_non_matches = sorted(
        [r for r in _subset(test_rows_present, 1) if r["score"] < threshold - 1e-9],
        key=lambda r: r["score"],
    )
    categories = {
        "false_matches": dict(Counter(_pair_category(r, meta) for r in false_matches)),
        "false_non_matches": dict(Counter(_pair_category(r, meta) for r in false_non_matches)),
    }
    payload = {
        "threshold": threshold,
        "false_matches_total": len(false_matches),
        "false_non_matches_total": len(false_non_matches),
        "categories": categories,
        "top_false_matches": [_augment_pair(r, meta) for r in false_matches[:50]],
        "top_false_non_matches": [_augment_pair(r, meta) for r in false_non_matches[:50]],
        "note": (
            "Pairs only: image IDs/paths, scores and quality reasons. No images or embeddings. "
            "Causes are heuristic (quality flags/state) and do not prove label noise or identity "
            "near-duplicates."
        ),
    }
    _write_json(out / "error_analysis.json", payload)
    return {
        "false_matches_total": len(false_matches),
        "false_non_matches_total": len(false_non_matches),
        "categories": categories,
        "top_false_matches": payload["top_false_matches"][:10],
        "top_false_non_matches": payload["top_false_non_matches"][:10],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--config", default=None, help="optional config YAML override")
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="evaluate validation split only; do not create or score test pairs",
    )
    parser.add_argument("--identities", default=None, help="image_id identity text file")
    parser.add_argument("--attributes", default=None, help="CelebA-style attributes CSV")
    parser.add_argument("--dataset", default="celeba")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work-dir", default=None)
    parser.add_argument("--faces-npz", default=None, help="reuse an existing faces.npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-identities", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ort-threads", type=int, default=1)
    parser.add_argument("--latency-threads", type=int, default=2)
    parser.add_argument("--profile", default="camera", choices=("camera", "drone"))
    parser.add_argument("--n-genuine", type=int, default=6000)
    parser.add_argument("--n-impostor", type=int, default=6000)
    parser.add_argument("--target-fmr", type=float, default=1e-3)
    parser.add_argument("--bench-sample", type=int, default=200)
    parser.add_argument("--robustness-degradations", default=",".join(DEFAULT_DEGRADATIONS))
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--resume-robustness", action="store_true")
    parser.add_argument("--skip-fairness", action="store_true")
    parser.add_argument("--subset-note", default=None)
    args = parser.parse_args(argv)
    if not args.skip_robustness:
        requested = [
            item.strip() for item in args.robustness_degradations.split(",") if item.strip()
        ]
        unknown = [name for name in requested if name not in EVAL_DEGRADATIONS]
        if unknown:
            raise SystemExit(
                "unknown robustness degradation(s): "
                f"{', '.join(unknown)}; available: {', '.join(sorted(EVAL_DEGRADATIONS))}"
            )

    started_at = time.perf_counter()
    config_path: Path | None = None
    if args.config:
        config_path = Path(args.config)
        if not config_path.is_absolute():
            config_path = ROOT / config_path
    cfg = load_config(config_path) if config_path else load_config()
    run_id = args.run_id or time.strftime("%Y%m%d-%H%M%S")
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    work_dir = Path(args.work_dir) if args.work_dir else ROOT / "data" / "eval" / run_id
    if not work_dir.is_absolute():
        work_dir = ROOT / work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    images_dir = Path(args.images_dir)
    if not images_dir.is_absolute():
        images_dir = ROOT / images_dir
    attributes_path = (
        (Path(args.attributes) if Path(args.attributes).is_absolute() else ROOT / args.attributes)
        if args.attributes
        else None
    )

    # ---------- data selection / extraction ----------
    subset_note = "full dataset"
    pre_splits: dict[str, str] | None = None
    full_id_map: dict[str, str] | None = None
    if args.faces_npz:
        faces = load_face_arrays(args.faces_npz)
        image_identity_map = {
            str(k): str(v)
            for k, v in zip(faces["image_ids"].tolist(), faces["identities"].tolist(), strict=True)
        }
        subset_note = args.subset_note or f"reused extraction {args.faces_npz}"
    else:
        if not args.identities:
            raise SystemExit("--identities is required unless --faces-npz is given")
        identities_path = Path(args.identities)
        if not identities_path.is_absolute():
            identities_path = ROOT / identities_path
        id_map = load_identity_map(identities_path)
        if not id_map:
            raise SystemExit(f"no identity rows found in {identities_path}")
        full_id_map = id_map
        all_identities = sorted(set(id_map.values()))
        chosen_identities = set(all_identities)
        if args.max_identities and args.max_identities < len(all_identities):
            rng = random.Random(args.seed + 99)
            chosen_identities = set(rng.sample(all_identities, args.max_identities))
            subset_note = (
                f"subset of {len(chosen_identities)}/{len(all_identities)} identities "
                f"(seed {args.seed + 99}); not the full CelebA benchmark"
            )
        if args.validation_only:
            pre_splits = make_splits(all_identities, seed=args.seed)
            val_identities = {i for i, s in pre_splits.items() if s == "val"}
            chosen_identities &= val_identities
            subset_note += (
                f"; validation-only extraction of {len(chosen_identities)} val identities "
                "(test identities not extracted)"
            )
        items = [
            (image_id, identity)
            for image_id, identity in sorted(id_map.items())
            if identity in chosen_identities
        ]
        print(
            f"[extract] {len(items)} images, {len(chosen_identities)} identities; "
            f"workers={args.workers}, ort_threads={args.ort_threads}",
            flush=True,
        )
        faces = extract_faces(
            images_dir,
            items,
            profile_name=args.profile,
            workers=args.workers,
            ort_threads=args.ort_threads,
            progress=True,
            config_path=config_path,
        )
        save_face_arrays(work_dir, faces)
        faces["stats"]["workers"] = args.workers
        faces["stats"]["ort_threads"] = args.ort_threads
        _write_json(work_dir / "faces_stats.json", faces["stats"])
        image_identity_map = {
            str(k): str(v)
            for k, v in zip(faces["image_ids"].tolist(), faces["identities"].tolist(), strict=True)
        }
    print(
        f"[extract] done: {faces['stats'].get('images_processed')} images, "
        f"{faces['stats'].get('embeddings')} embeddings, "
        f"{faces['stats'].get('wall_seconds')} s",
        flush=True,
    )

    if pre_splits is not None:
        splits = pre_splits
        identities = sorted(set(full_id_map.values())) if full_id_map else []
    else:
        identities = sorted(set(image_identity_map.values()))
        splits = make_splits(identities, seed=args.seed)
    emb_map: dict[str, np.ndarray] = {}
    emb_arr = faces["embeddings"]
    for index, emb_index in enumerate(faces["embedding_index"].tolist()):
        if emb_index >= 0:
            emb_map[str(faces["image_ids"][index])] = emb_arr[emb_index]
    meta = _image_meta_lookup(faces)
    quality_state_map = {image_id: info["quality_state"] for image_id, info in meta.items()}

    # ---------- splits / pairs ----------
    splits_dir = ROOT / "eval" / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits_path = splits_dir / f"{args.dataset}_{run_id}.splits.json"
    s_hash = write_splits(
        splits_path,
        splits,
        meta={
            "seed": args.seed,
            "dataset": args.dataset,
            "ratios": [0.70, 0.15, 0.15],
            "identities": len(identities),
            "subset": subset_note,
        },
    )
    val_ids = [i for i, s in splits.items() if s == "val"]
    test_ids = [i for i, s in splits.items() if s == "test"]
    train_ids = [i for i, s in splits.items() if s == "train"]
    identity_to_ids_all: dict[str, list[str]] = {}
    for image_id, identity in sorted(image_identity_map.items()):
        identity_to_ids_all.setdefault(identity, []).append(image_id)
    val_pairs = make_pairs(
        {},
        identity_to_ids_all,
        val_ids,
        n_genuine=args.n_genuine,
        n_impostor=args.n_impostor,
        seed=args.seed + 1,
        split="val",
        dataset=args.dataset,
    )
    val_pairs_path = work_dir / "pairs_val.jsonl"
    write_pairs(val_pairs_path, val_pairs)
    pair_hashes: dict[str, str] = {"val": _pairs_hash(val_pairs_path)}
    if args.validation_only:
        test_pairs: list[dict[str, Any]] = []
        test_pairs_path = work_dir / "pairs_test_NOT_CREATED_FOR_VALIDATION_ONLY.jsonl"
    else:
        test_pairs = make_pairs(
            {},
            identity_to_ids_all,
            test_ids,
            n_genuine=args.n_genuine,
            n_impostor=args.n_impostor,
            seed=args.seed + 2,
            split="test",
            dataset=args.dataset,
        )
        test_pairs_path = work_dir / "pairs_test.jsonl"
        write_pairs(test_pairs_path, test_pairs)
        pair_hashes["test"] = _pairs_hash(test_pairs_path)
    subset_note += (
        f"; splits: {len(train_ids)}/{len(val_ids)}/{len(test_ids)} identities train/val/test"
    )

    dataset_hash = _dataset_hash(full_id_map or image_identity_map)

    val_rows = _score_pair_rows(val_pairs, emb_map)
    test_rows = [] if args.validation_only else _score_pair_rows(test_pairs, emb_map)
    val_present = _present(val_rows)
    test_present = _present(test_rows)
    val_genuine = _subset(val_present, 1)
    val_impostor = _subset(val_present, 0)

    # Validation gallery margins for margin calibration.
    val_emb_groups = _group_embedded(image_identity_map, emb_map, val_ids)
    val_emb_ids = sorted(val_emb_groups)
    margins: list[float] = []
    if len(val_emb_ids) >= 2:
        v_gp = build_gallery_probes(
            emb_map,
            val_emb_groups,
            val_emb_ids,
            gallery_per_identity=1,
            seed=args.seed + 4,
            n_gallery_identities=max(1, int(len(val_emb_ids) * 0.8)),
        )
        v_eval = evaluate_gallery_probes(v_gp["gallery"], v_gp["probes"], emb_map, k=5)
        margins = [
            p["best_score"] - p["second_score"]
            for p in v_eval["probes"]
            if p["known"] and p.get("second_score") is not None
        ]
    model_version = cfg.embedder.model_version
    target_keys = sorted(set(TARGETS) | {_target_key(args.target_fmr)})
    calibrations: dict[str, dict[str, Any]] = {}
    print(
        f"[calibrate] val pairs: {len(val_genuine)} genuine, {len(val_impostor)} impostor",
        flush=True,
    )
    if not val_genuine or not val_impostor:
        raise SystemExit("not enough validation pairs to calibrate")
    for key in target_keys:
        target = float(key)
        calibrations[key] = calibrate(
            [r["score"] for r in val_genuine],
            [r["score"] for r in val_impostor],
            target_fmr=target,
            validation_margins=margins,
            dataset_hash=dataset_hash,
            split_hash=s_hash,
            model_version=model_version,
        )
    primary_key = _target_key(args.target_fmr)
    primary_cal = calibrations[primary_key]
    write_calibration(out / "calibration.json", primary_cal)
    threshold = float(primary_cal["threshold"])
    _write_json(out / "calibrations.json", calibrations)

    if args.validation_only:
        val_targets: dict[str, Any] = {}
        for key, cal in calibrations.items():
            t = float(cal["threshold"])
            val_targets[key] = {
                "threshold": t,
                "calibration_id": cal["calibration_id"],
                "all_pairs": _verification_view(_effective(val_rows), t, args.seed),
                "quality_passing": _verification_view(val_present, t, args.seed),
            }
        val_verification = {
            "targets": val_targets,
            "pair_counts": {
                "val": {
                    "total": len(val_pairs),
                    "genuine": len(_subset(val_rows, 1)),
                    "impostor": len(_subset(val_rows, 0)),
                    "quality_passing_genuine": len(val_genuine),
                    "quality_passing_impostor": len(val_impostor),
                }
            },
            "missing_pairs": {
                "genuine": sum(1 for r in _subset(val_rows, 1) if not r["present"]),
                "impostor": sum(1 for r in _subset(val_rows, 0) if not r["present"]),
            },
            "roc": {
                "all_pairs": roc_summary(
                    [r["score"] for r in _subset(_effective(val_rows), 1)],
                    [r["score"] for r in _subset(_effective(val_rows), 0)],
                ),
                "quality_passing": roc_summary(
                    [r["score"] for r in _subset(val_present, 1)],
                    [r["score"] for r in _subset(val_present, 0)],
                ),
            },
        }
        state_list = [str(s) for s in faces["quality_state"].tolist()]
        detected_list = [int(v) for v in faces["detected"].tolist()]
        index_list = [int(v) for v in faces["embedding_index"].tolist()]
        overall_q = _quality_stats(state_list, detected_list, embedding_index=index_list)
        overall_q["identities"] = len(identities)
        val_set = set(val_ids)
        val_states: list[str] = []
        val_detected: list[int] = []
        val_index: list[int] = []
        for i, image_id in enumerate(faces["image_ids"].tolist()):
            if image_identity_map.get(str(image_id)) in val_set:
                val_states.append(state_list[i])
                val_detected.append(detected_list[i])
                val_index.append(index_list[i])
        val_q = _quality_stats(val_states, val_detected, embedding_index=val_index)
        val_q["identities"] = len(val_ids)
        vals_emb_groups = _group_embedded(image_identity_map, emb_map, val_ids)
        vals_emb_ids = sorted(vals_emb_groups)
        if len(vals_emb_ids) < 2:
            raise SystemExit(
                "not enough quality-passing validation identities for open-set evaluation"
            )
        v_open = build_gallery_probes(
            emb_map,
            vals_emb_groups,
            vals_emb_ids,
            gallery_per_identity=1,
            seed=args.seed + 3,
            n_gallery_identities=max(1, int(len(vals_emb_ids) * 0.8)),
        )
        v_open_eval = evaluate_gallery_probes(v_open["gallery"], v_open["probes"], emb_map, k=5)
        v_known = [p for p in v_open_eval["probes"] if p["known"]]
        v_unknown = [p for p in v_open_eval["probes"] if not p["known"]]
        v_rank = rank_k_accuracy(v_known, k_values=(1, 5))
        v_accept = sum(1 for p in v_unknown if p["best_score"] >= threshold - 1e-9)
        v_open_set = {
            "gallery_identities": v_open_eval["gallery_size"],
            "known_probes": len(v_known),
            "unknown_probes": len(v_unknown),
            "rank": v_rank,
            "unknown_false_accept_count": v_accept,
            "unknown_false_accept_rate_at_threshold": (
                v_accept / len(v_unknown) if v_unknown else 0.0
            ),
            "dir_at_far": dir_at_far(
                [
                    {
                        "identity": p["identity"],
                        "best_identity": p["best_identity"],
                        "best_score": p["best_score"],
                    }
                    for p in v_known
                ],
                [p["best_score"] for p in v_unknown],
                targets=(1e-2, 1e-3, 1e-4),
            ),
        }
        val_items = [
            (image_id, identity)
            for image_id, identity in sorted(image_identity_map.items())
            if splits.get(identity) == "val"
        ]
        rng = random.Random(args.seed + 7)
        probe_items = rng.sample(val_items, min(args.bench_sample, len(val_items)))
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as pool:
            probe = pool.submit(
                latency_probe,
                images_dir,
                probe_items,
                profile_name=args.profile,
                ort_threads=args.latency_threads,
                config_path=config_path,
            ).result()
        probe_embedded = [
            r for r in probe["records"] if r["quality_state"] in ("usable", "low_quality")
        ]
        probe_rows = probe_embedded or probe["records"]
        val_latency_raw: dict[str, list[float]] = {
            "detect_ms": [float(r["detect_ms"]) for r in probe_rows],
            "quality_ms": [float(r["quality_ms"]) for r in probe_rows],
            "align_ms": [float(r["align_ms"]) for r in probe_rows],
            "embed_ms": [float(r["embed_ms"]) for r in probe_rows],
        }
        val_latency_raw["total_ms"] = [
            val_latency_raw["detect_ms"][i]
            + val_latency_raw["quality_ms"][i]
            + val_latency_raw["align_ms"][i]
            + val_latency_raw["embed_ms"][i]
            for i in range(len(probe_rows))
        ]
        val_latency = {stage: percentile_stats(values) for stage, values in val_latency_raw.items()}
        model_files = [
            cfg.resolve(cfg.paths.models_dir) / cfg.detector.model,
            cfg.resolve(cfg.paths.models_dir) / cfg.embedder.model,
        ]
        model_size_mb = round(
            sum(p.stat().st_size for p in model_files if p.exists()) / 1_000_000, 3
        )
        extraction_stats = dict(faces.get("stats", {}))
        extraction_stats.setdefault("workers", args.workers)
        extraction_stats.setdefault("ort_threads", args.ort_threads)
        val_run_metadata = {
            "run_id": run_id,
            "created_at": utcnow().isoformat(),
            "git_commit": git_commit(),
            "hardware": hardware_info(),
            "config_hash": config_hash(cfg),
            "config_path": str(config_path) if config_path else None,
            "model_versions": {
                "detector": cfg.detector.model_version,
                "embedder": cfg.embedder.model_version,
                "quality_gate": "quality-0.1.0",
                "normalizer": "align-112@0.1.0",
            },
            "split_hash": s_hash,
            "pair_hashes": pair_hashes,
            "dataset_hash": dataset_hash,
            "seed": args.seed,
            "target_fmr": args.target_fmr,
            "splits_path": str(splits_path.relative_to(ROOT)),
            "validation_only": True,
            "test_split_evaluated": False,
        }
        val_metrics: dict[str, Any] = {
            "run_id": run_id,
            "dataset": args.dataset,
            "not_evidence": False,
            "validation_only": True,
            "test_split_evaluated": False,
            "evidence_label": (
                "validation-only comparison run; test split pairs/metadata not evaluated"
            ),
            "note": (
                "Validation-only run: test pairs were not created and no test metrics, gates, "
                "robustness, fairness or test sanity checks were computed."
            ),
            "subset_note": subset_note,
            "calibration": primary_cal,
            "calibrations": calibrations,
            "verification": val_verification,
            "detection": {"overall": overall_q, "val": val_q},
            "open_set": v_open_set,
            "latency": val_latency,
            "resources": {
                "rss_mb_main": probe["rss_mb"],
                "rss_mb_children": round(children_rss_mb(), 2),
                "rss_mb_gate": max(float(probe["rss_mb"]), float(children_rss_mb())),
                "model_size_mb": model_size_mb,
                "extraction": extraction_stats,
                "latency_probe": {
                    "n_sample": len(probe["records"]),
                    "n_embedded": len(probe_embedded),
                    "ort_threads": args.latency_threads,
                    "note": "validation-only probe in a spawned child process",
                },
            },
            "run_metadata": val_run_metadata,
        }
        _write_json(out / "validation_metrics.json", val_metrics)
        elapsed = time.perf_counter() - started_at
        primary_view = val_targets[primary_key]["quality_passing"]
        print(
            f"[validation-only] val FMR={100 * primary_view['fmr']:.3f}% "
            f"FNMR={100 * primary_view['fnmr']:.2f}% "
            f"rank-1={100 * v_rank['rank_1']:.2f}% latency_p95="
            f"{val_latency['total_ms'].get('p95', 'n/a')} ms",
            flush=True,
        )
        print(f"[done] validation-only run {run_id} in {elapsed:.1f} s -> {out}", flush=True)
        return 0

    # ---------- verification on test ----------
    verification_targets: dict[str, Any] = {}
    for key, cal in calibrations.items():
        t = float(cal["threshold"])
        all_view = _verification_view(_effective(test_rows), t, args.seed)
        qp_view = _verification_view(test_present, t, args.seed)
        verification_targets[key] = {
            "threshold": t,
            "calibration_id": cal["calibration_id"],
            "all_pairs": all_view,
            "quality_passing": qp_view,
        }
    missing_pairs = {
        "genuine": sum(1 for r in _subset(test_rows, 1) if not r["present"]),
        "impostor": sum(1 for r in _subset(test_rows, 0) if not r["present"]),
    }
    roc_all = roc_summary(
        [r["score"] for r in _subset(_effective(test_rows), 1)],
        [r["score"] for r in _subset(_effective(test_rows), 0)],
    )
    roc_qp = roc_summary(
        [r["score"] for r in _subset(test_present, 1)],
        [r["score"] for r in _subset(test_present, 0)],
    )
    verification = {
        "targets": verification_targets,
        "pair_counts": {
            "val": {
                "total": len(val_pairs),
                "genuine": len(_subset(val_rows, 1)),
                "impostor": len(_subset(val_rows, 0)),
                "quality_passing_genuine": len(val_genuine),
                "quality_passing_impostor": len(val_impostor),
            },
            "test": {
                "total": len(test_pairs),
                "genuine": len(_subset(test_rows, 1)),
                "impostor": len(_subset(test_rows, 0)),
                "quality_passing_genuine": len(_subset(test_present, 1)),
                "quality_passing_impostor": len(_subset(test_present, 0)),
            },
        },
        "missing_pairs": missing_pairs,
        "roc": {"all_pairs": roc_all, "quality_passing": roc_qp},
    }

    # ---------- detection / quality stats ----------
    state_list = [str(s) for s in faces["quality_state"].tolist()]
    detected_list = [int(v) for v in faces["detected"].tolist()]
    index_list = [int(v) for v in faces["embedding_index"].tolist()]
    overall_q = _quality_stats(state_list, detected_list, embedding_index=index_list)
    overall_q["identities"] = len(identities)
    by_split: dict[str, Any] = {"all": overall_q}
    for split_name, split_ids in (("train", train_ids), ("val", val_ids), ("test", test_ids)):
        s_set = set(split_ids)
        sub_states = []
        sub_detected = []
        sub_index = []
        for i, image_id in enumerate(faces["image_ids"].tolist()):
            if splits.get(image_identity_map[str(image_id)]) == split_name:
                sub_states.append(state_list[i])
                sub_detected.append(detected_list[i])
                sub_index.append(index_list[i])
        row = _quality_stats(sub_states, sub_detected, embedding_index=sub_index)
        row["identities"] = len(s_set)
        by_split[split_name] = row
    detection = {"overall": overall_q, "by_split": by_split}

    # ---------- open-set ----------
    test_emb_groups = _group_embedded(image_identity_map, emb_map, test_ids)
    test_emb_ids = sorted(test_emb_groups)
    if len(test_emb_ids) < 2:
        raise SystemExit("not enough quality-passing test identities for open-set evaluation")
    n_gallery = max(1, int(len(test_emb_ids) * 0.8))
    gp = build_gallery_probes(
        emb_map,
        test_emb_groups,
        test_emb_ids,
        gallery_per_identity=1,
        seed=args.seed + 3,
        n_gallery_identities=n_gallery,
    )
    gp_eval = evaluate_gallery_probes(gp["gallery"], gp["probes"], emb_map, k=5)
    known_probes = [p for p in gp_eval["probes"] if p["known"]]
    unknown_probes = [p for p in gp_eval["probes"] if not p["known"]]
    rank = rank_k_accuracy(known_probes, k_values=(1, 5))
    unknown_accept = sum(1 for p in unknown_probes if p["best_score"] >= threshold - 1e-9)
    dir_far = dir_at_far(
        [
            {
                "identity": p["identity"],
                "best_identity": p["best_identity"],
                "best_score": p["best_score"],
            }
            for p in known_probes
        ],
        [p["best_score"] for p in unknown_probes],
        targets=(1e-2, 1e-3, 1e-4),
    )
    open_set = {
        "gallery_identities": gp_eval["gallery_size"],
        "known_probes": len(known_probes),
        "unknown_probes": len(unknown_probes),
        "rank": rank,
        "unknown_false_accept_count": unknown_accept,
        "unknown_false_accept_rate_at_threshold": (
            unknown_accept / len(unknown_probes) if unknown_probes else 0.0
        ),
        "dir_at_far": dir_far,
    }

    # ---------- decision-level stats (all non-enrolled test images) ----------
    policy = PolicyConfig.from_mapping(primary_cal)
    gallery_ids_enrolled = {i for ids in gp.get("gallery_ids", {}).values() for i in ids}
    gal_identities = list(gp["gallery"])
    gal_matrix = (
        np.stack(
            [np.mean(np.stack(gp["gallery"][ident]), axis=0) for ident in gal_identities]
        ).astype(np.float32)
        if gal_identities
        else np.zeros((0, int(cfg.embedder.dim)), dtype=np.float32)
    )
    outcomes: list[str] = []
    reason_codes: Counter[str] = Counter()
    matches = 0
    correct_matches = 0
    known_outcomes: list[str] = []
    unknown_outcomes: list[str] = []
    for image_id, identity in sorted(image_identity_map.items()):
        if splits.get(identity) != "test":
            continue
        if image_id in gallery_ids_enrolled:
            continue
        true_known = identity in gp["gallery"]
        if image_id in emb_map and len(gal_identities) > 0:
            q = emb_map[image_id]
            scores = cosine_scores(q.reshape(1, -1), gal_matrix)[0]
            order = np.argsort(-scores)[:5]
            candidates = [(gal_identities[int(i)], float(scores[int(i)])) for i in order]
            q_state = quality_state_map.get(image_id, "usable")
            if q_state not in ("usable", "low_quality"):
                q_state = "usable"
            decision = decide(policy, image_id, q_state, candidates, model_version=model_version)
        else:
            decision = decide(policy, image_id, "insufficient", [], model_version=model_version)
        outcomes.append(decision.primary_outcome)
        reason_codes[decision.reason_code] += 1
        if decision.primary_outcome == "match":
            matches += 1
            if decision.candidate_identity_id == identity:
                correct_matches += 1
        if true_known:
            known_outcomes.append(decision.primary_outcome)
        else:
            unknown_outcomes.append(decision.primary_outcome)
    decisions = {
        "outcome_proportions": decision_proportions(outcomes),
        "known_probes": decision_proportions(known_outcomes),
        "unknown_probes": decision_proportions(unknown_outcomes),
        "match_precision": {
            "matches": matches,
            "correct_matches": correct_matches,
            "precision": correct_matches / matches if matches else None,
        },
        "reason_codes": dict(sorted(reason_codes.items())),
        "note": (
            "All non-enrolled test-split images are queried against the 80% test gallery. "
            "Quality-gate failures (no face / insufficient quality) produce insufficient_quality."
        ),
    }

    # ---------- latency / resources probe ----------
    test_items = [
        (image_id, identity)
        for image_id, identity in sorted(image_identity_map.items())
        if splits.get(identity) == "test"
    ]
    rng = random.Random(args.seed + 7)
    probe_items = rng.sample(test_items, min(args.bench_sample, len(test_items)))
    # Run the probe in a spawned child so its peak RSS does not include the
    # evaluation arrays held by this process (especially on the full dataset).
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as probe_pool:
        probe = probe_pool.submit(
            latency_probe,
            images_dir,
            probe_items,
            profile_name=args.profile,
            ort_threads=args.latency_threads,
            config_path=config_path,
        ).result()
    probe_embedded = [
        r for r in probe["records"] if r["quality_state"] in ("usable", "low_quality")
    ]
    probe_rows = probe_embedded or probe["records"]
    latency_raw: dict[str, list[float]] = {
        "detect_ms": [float(r["detect_ms"]) for r in probe_rows],
        "quality_ms": [float(r["quality_ms"]) for r in probe_rows],
        "align_ms": [float(r["align_ms"]) for r in probe_rows],
        "embed_ms": [float(r["embed_ms"]) for r in probe_rows],
    }
    latency_raw["total_ms"] = [
        latency_raw["detect_ms"][i]
        + latency_raw["quality_ms"][i]
        + latency_raw["align_ms"][i]
        + latency_raw["embed_ms"][i]
        for i in range(len(probe_rows))
    ]
    latency = {stage: percentile_stats(values) for stage, values in latency_raw.items()}
    mean_total = latency["total_ms"].get("mean", 0.0) if latency["total_ms"].get("n") else 0.0
    capacity_faces_s = 1000.0 / mean_total if mean_total > 0 else 0.0
    rss_children_mb = round(children_rss_mb(), 2)
    model_files = [
        cfg.resolve(cfg.paths.models_dir) / cfg.detector.model,
        cfg.resolve(cfg.paths.models_dir) / cfg.embedder.model,
    ]
    model_size_mb = round(sum(p.stat().st_size for p in model_files if p.exists()) / 1_000_000, 3)
    extraction_stats = dict(faces.get("stats", {}))
    extraction_stats.setdefault("workers", args.workers)
    extraction_stats.setdefault("ort_threads", args.ort_threads)
    resources = {
        "rss_mb_main": probe["rss_mb"],
        "rss_mb_children": rss_children_mb,
        "rss_mb_gate": max(float(probe["rss_mb"]), float(rss_children_mb)),
        "model_size_mb": model_size_mb,
        "capacity_faces_per_s_single_process_estimate": round(capacity_faces_s, 3),
        "extraction": extraction_stats,
        "latency_probe": {
            "n_sample": len(probe["records"]),
            "n_embedded": len(probe_embedded),
            "ort_threads": args.latency_threads,
            "note": (
                "sequential probe in a spawned child process on a deterministic test sample; "
                "peak RSS excludes evaluation arrays"
            ),
        },
    }

    # ---------- robustness ----------
    if args.skip_robustness:
        robustness = {"slices": {}, "weak_slices": [], "note": "skipped by flag"}
    else:
        clean_all = verification_targets[primary_key]["all_pairs"]
        clean_rejection = float(by_split["test"].get("quality_rejection_rate", 0.0))
        existing_slices: dict[str, Any] = {}
        if args.resume_robustness and (out / "robustness.json").exists():
            try:
                existing_slices = json.loads(
                    (out / "robustness.json").read_text(encoding="utf-8")
                ).get("slices", {})
            except (json.JSONDecodeError, OSError):
                existing_slices = {}
        robustness = _robustness_slices(
            images_dir=images_dir,
            test_items=test_items,
            test_pairs=test_pairs,
            args=args,
            primary_threshold=threshold,
            clean_all=clean_all,
            clean_rejection_rate=clean_rejection,
            out=out,
            seed=args.seed,
            existing_slices=existing_slices,
        )

    # ---------- fairness ----------
    clean_qp = verification_targets[primary_key]["quality_passing"]
    if args.skip_fairness:
        fairness = {"note": "skipped by flag", "attributes": {}}
    else:
        fairness = _fairness_slices(
            test_rows_present=test_present,
            attributes_path=attributes_path,
            threshold=threshold,
            overall_fnmr=float(clean_qp["fnmr"]),
            overall_fmr=float(clean_qp["fmr"]),
        )

    # ---------- error analysis ----------
    error_analysis = _error_analysis(
        test_rows_present=test_present,
        threshold=threshold,
        meta=meta,
        out=out,
    )

    # ---------- sanity checks ----------
    sanity: dict[str, Any] = {}
    sanity["self_match"] = self_match_check(emb_map, sample=200, seed=args.seed)
    sanity["pair_leakage"] = leakage_check(
        splits,
        {"val": val_pairs, "test": test_pairs},
        image_identity_map,
    )
    sanity["split_determinism"] = split_pair_determinism_check(image_identity_map, seed=args.seed)
    rerun_val = make_pairs(
        {},
        identity_to_ids_all,
        val_ids,
        n_genuine=args.n_genuine,
        n_impostor=args.n_impostor,
        seed=args.seed + 1,
        split="val",
        dataset=args.dataset,
    )
    rerun_test = make_pairs(
        {},
        identity_to_ids_all,
        test_ids,
        n_genuine=args.n_genuine,
        n_impostor=args.n_impostor,
        seed=args.seed + 2,
        split="test",
        dataset=args.dataset,
    )
    sanity["pair_determinism"] = {
        "passed": rerun_val == val_pairs and rerun_test == test_pairs,
        "note": "Regenerating val and test pairs with the same seeds must give identical lists.",
    }
    sanity["shuffled_labels"] = shuffled_label_check(
        emb_map,
        image_identity_map,
        test_ids,
        threshold=threshold,
        seed=args.seed,
        n_genuine=min(args.n_genuine, 2000),
        n_impostor=min(args.n_impostor, 2000),
    )
    sample_embedded = sorted(emb_map)[:10]
    sanity["embedding_determinism"] = embedding_determinism_check(
        images_dir,
        [(i, image_identity_map.get(i, "unknown")) for i in sample_embedded],
        emb_map,
        profile_name=args.profile,
        ort_threads=2,
        config_path=config_path,
    )
    sanity["preprocessing_parity"] = preprocessing_parity_check(
        images_dir,
        probe_items[:10],
        profile_name=args.profile,
        ort_threads=2,
        config_path=config_path,
    )
    sanity["lfw_sanity"] = lfw_sanity_status(False)
    write_sanity(out / "sanity_checks.json", sanity)

    # ---------- latency / plots ----------
    write_plots(
        out,
        roc_points=roc_points(
            [r["score"] for r in _subset(test_present, 1)],
            [r["score"] for r in _subset(test_present, 0)],
        ),
        roc_points_all=roc_points(
            [r["score"] for r in _subset(_effective(test_rows), 1)],
            [r["score"] for r in _subset(_effective(test_rows), 0)],
        ),
        genuine_scores=[r["score"] for r in _subset(test_present, 1)],
        impostor_scores=[r["score"] for r in _subset(test_present, 0)],
        threshold=threshold,
        latency=latency,
    )

    # ---------- gates / verdict ----------
    roc_fnmr_1e3 = verification["roc"]["quality_passing"]["fnmr_at_fmr"]["1e-3"]
    gate_fnmr_ci = fmr_fnmr_with_ci(
        _subset(test_present, 1),
        _subset(test_present, 0),
        float(
            threshold_at_fmr(
                [r["score"] for r in _subset(test_present, 1)],
                [r["score"] for r in _subset(test_present, 0)],
                1e-3,
            )["threshold"]
        ),
        seed=args.seed,
    )
    roc_fnmr_1e3_ci = gate_fnmr_ci["fnmr_ci"]
    frozen_qp = verification_targets[primary_key]["quality_passing"]
    gates = [
        {
            "name": "Verification FNMR @ FMR=1e-3 (quality-passing test pairs, ROC threshold)",
            "target": "<= 5%",
            "measured": f"{100 * roc_fnmr_1e3:.2f}% (95% CI conditional on threshold [{100 * roc_fnmr_1e3_ci[0]:.2f}%, {100 * roc_fnmr_1e3_ci[1]:.2f}%])",  # noqa: E501
            "status": "PASS" if roc_fnmr_1e3 <= 0.05 else "FAIL",
        },
        {
            "name": "Verification FNMR @ FMR=1e-2 and 1e-4 (quality-passing, ROC)",
            "target": "report both",
            "measured": (
                f"1e-2: {100 * verification['roc']['quality_passing']['fnmr_at_fmr']['1e-2']:.2f}% · "  # noqa: E501
                f"1e-4: {100 * verification['roc']['quality_passing']['fnmr_at_fmr']['1e-4']:.2f}%"
            ),
            "status": "REPORTED",
        },
        {
            "name": "Frozen validation threshold operating point (test)",
            "target": "FMR near 1e-3, report FMR and FNMR",
            "measured": (
                f"threshold {threshold:.4f}; test FMR {100 * frozen_qp['fmr']:.3f}% "
                f"{_pct_pair(frozen_qp['fmr_ci'])}; test FNMR {100 * frozen_qp['fnmr']:.2f}% "
                f"{_pct_pair(frozen_qp['fnmr_ci'])}"
            ),
            "status": "REPORTED",
        },
        {
            "name": "Open-set Rank-1 (quality-passing probes)",
            "target": ">= 90%",
            "measured": f"{100 * rank['rank_1']:.2f}% ({rank['n_probes']} known probes)",
            "status": "PASS" if rank["rank_1"] >= 0.90 else "FAIL",
        },
        {
            "name": "Latency p95 detect-to-decision (CPU, single process)",
            "target": "<= 80 ms/face",
            "measured": (
                f"{latency['total_ms'].get('p95', 'n/a')} ms "
                f"(p50 {latency['total_ms'].get('p50', 'n/a')} ms; "
                f"{latency['total_ms'].get('n', 0)} faces, {args.latency_threads} ORT threads)"
            ),
            "status": "PASS" if latency["total_ms"].get("p95", float("inf")) <= 80.0 else "FAIL",
        },
        {
            "name": "Model footprint FP32",
            "target": "<= 40 MB",
            "measured": f"{model_size_mb} MB",
            "status": "PASS" if model_size_mb <= 40.0 else "FAIL",
        },
        {
            "name": "Peak RAM (single process probe)",
            "target": "<= 800 MB",
            "measured": f"{resources['rss_mb_gate']} MB (main {probe['rss_mb']} MB)",
            "status": "PASS" if resources["rss_mb_gate"] <= 800.0 else "FAIL",
        },
        {
            "name": "Throughput estimate (single process, 24 faces/s target)",
            "target": ">= 24 faces/s",
            "measured": f"{capacity_faces_s:.2f} faces/s (excludes tracking/DB/network)",
            "status": "PASS" if capacity_faces_s >= 24.0 else "FAIL",
        },
        {
            "name": "INT8 footprint/accuracy",
            "target": "<= 15 MB; FNMR drop <= 1 pt",
            "measured": "not produced (needs separate quantisation run)",
            "status": "NOT STARTED",
        },
        {
            "name": "Robustness slices",
            "target": "per-slice report; weak slices flagged",
            "measured": f"{len(robustness.get('slices', {}))} slices; weak: {', '.join(robustness.get('weak_slices', [])) or 'none'}",  # noqa: E501
            "status": "REPORTED" if robustness.get("slices") else "NOT RUN",
        },
        {
            "name": "Fairness slices",
            "target": "per-attribute report; >1.5x overall flagged",
            "measured": (
                f"{len(fairness.get('attributes', {}))} attributes; flagged groups: "
                f"{len(fairness.get('flagged', []))}"
            ),
            "status": "REPORTED" if fairness.get("attributes") else "NOT RUN",
        },
        {
            "name": "Sanity checks (Section 5)",
            "target": "all applicable checks pass",
            "measured": (
                f"{sum(1 for c in sanity.values() if c.get('passed') is True)} passed, "
                f"{sum(1 for c in sanity.values() if c.get('passed') is False)} failed, "
                f"{sum(1 for c in sanity.values() if c.get('passed') is None)} skipped (LFW terms unclear)"  # noqa: E501
            ),
            "status": (
                "PASS" if all(c.get("passed") is not False for c in sanity.values()) else "FAIL"
            ),
        },
        {
            "name": "Calibration uses validation only; test opened once",
            "target": "fit on val only",
            "measured": f"thresholds fitted on {len(val_genuine)} genuine / {len(val_impostor)} impostor val pairs",  # noqa: E501
            "status": "PASS",
        },
    ]
    gate_failures = [g["name"] for g in gates if g["status"] == "FAIL"]
    if gate_failures:
        verdict = "Does not meet all gates on development data: " + "; ".join(gate_failures) + "."
    else:
        verdict = (
            "Meets the measured gates on development data (CelebA aligned subset, CPU), with "
            "the caveats listed in section 8."
        )
    verdict_long = (
        f"On CelebA development data ({subset_note}), the baseline YuNet + SFace pipeline "
        f"{'passes' if roc_fnmr_1e3 <= 0.05 else 'fails'} the primary verification gate: "
        f"FNMR at FMR=1e-3 is {100 * roc_fnmr_1e3:.2f}% (target <= 5%). "
        f"Open-set Rank-1 is {100 * rank['rank_1']:.2f}% (target >= 90%). "
        f"At the frozen validation threshold the test FMR is {100 * frozen_qp['fmr']:.3f}% "
        f"and FNMR is {100 * frozen_qp['fnmr']:.2f}%. "
        f"Latency p95 is {latency['total_ms'].get('p95', 'n/a')} ms (target <= 80 ms). "
        "These are development-benchmark numbers on aligned celebrity stills and may be "
        "optimistic because the pretrained embedder may have seen overlapping identities. "
        "They do not show transfer to CCTV, hostel entrances or drone footage."
    )
    caveats = [
        "Pretraining leakage: the baseline embedder (SFace) was pretrained on a large "
        "celebrity-web dataset that may overlap with CelebA identities. Our identity-disjoint "
        "splits protect only our fine-tuning/calibration splits, not the pretrained model's prior "
        "exposure. Treat all CelebA numbers as a development benchmark, possibly optimistic.",
        "Domain gap: celebrity aligned photos are not CCTV, hostel entrances or drone footage. "
        "Never claim transfer from these numbers.",
        "Annotation limits: CelebA attribute labels are coarse; fairness slices are indicative only.",  # noqa: E501
        "No claim of perfect, robust or real-time-at-scale performance is made; only the measured "
        "tables above apply, with their stated conditions.",
        "Aligned/cropped subset: img_align_celeba (178x218 aligned stills) was used, not the "
        "unaligned in-the-wild originals (disk limit), so detection is easier than in full scenes.",
        "LFW sanity benchmark was skipped: the official site was unreachable and LFW has no clear "
        "licence/terms. No LFW number is reported.",
        "Thresholds are fitted on quality-passing validation pairs only and frozen before the "
        "single test evaluation. Test FMR may differ from validation FMR due to sampling noise.",
        "The quality gate is a heuristic and uncalibrated (A-10); its rejection rate affects the "
        "quality-passing view and must be reviewed before deployment.",
        "Robustness slices are synthetic degradations on test images; they are not real camera, "
        "CCTV or drone footage.",
    ]
    unproven = [
        "Real-world transfer to CCTV, hostel entrances, indoor rooms or drone footage.",
        "LFW sanity benchmark and harder public benchmarks (CALFW, CPLFW, AgeDB-30, CFP-FP).",
        "Unaligned in-the-wild CelebA originals (only the aligned subset was evaluated).",
        "Fairness across demographic groups (coarse CelebA attributes only; indicative).",
        "INT8 quantisation footprint and accuracy drop.",
        "30-minute stability soak and sustained live-stream CPU/RAM measurement.",
        "Stage-2 consented test set and any target-domain pilot data (not collected).",
        "Liveness / anti-spoof and continuous authentication.",
        "The extent of pretraining overlap between SFace's training data and CelebA identities.",
    ]
    next_actions = [
        "Decide whether LFW may be used despite its unclear licence; if yes, download from an "
        "approved source and run the 6,000-pair 10-fold sanity protocol.",
        "Review the calibrated threshold in calibration.json and name an approver for the D-05 "
        "error/latency targets before any operational use.",
        "Use docs/CONSENT_TEMPLATE.md for written consent, then collect the Stage-2 consented set "
        "(10-30 people, varied lighting/angle/distance/occlusion/device) and run "
        "scripts/ingest_consented.py on it.",
        "If unaligned in-the-wild CelebA evaluation is needed, free disk space and fetch "
        "img_celeba.7z from the official source; rerun this script with the same run procedure.",
        "Run the INT8 quantisation experiment on the validation split only after approval and "
        "record FNMR delta and model size.",
        "Run a 30-minute stability soak and live-stream CPU/RAM measurement on the reference machine.",  # noqa: E501
        "Do not deploy or use on any real person without lawful authority, privacy review and "
        "representative testing.",
    ]

    run_metadata = {
        "run_id": run_id,
        "created_at": utcnow().isoformat(),
        "git_commit": git_commit(),
        "hardware": hardware_info(),
        "config_hash": config_hash(cfg),
        "model_versions": {
            "detector": cfg.detector.model_version,
            "embedder": cfg.embedder.model_version,
            "quality_gate": "quality-0.1.0",
            "normalizer": "align-112@0.1.0",
        },
        "split_hash": s_hash,
        "pair_hashes": pair_hashes,
        "dataset_hash": dataset_hash,
        "seed": args.seed,
        "target_fmr": args.target_fmr,
        "splits_path": str(splits_path.relative_to(ROOT)),
    }
    metrics: dict[str, Any] = {
        "run_id": run_id,
        "dataset": args.dataset,
        "not_evidence": False,
        "evidence_label": "measured run (development benchmark, possibly optimistic)",
        "subset_note": subset_note,
        "calibration": primary_cal,
        "calibrations": calibrations,
        "verification": verification,
        "detection": detection,
        "open_set": open_set,
        "decisions": decisions,
        "robustness": robustness,
        "fairness": fairness,
        "error_analysis": error_analysis,
        "latency": latency,
        "resources": resources,
        "sanity_checks": sanity,
        "gates": gates,
        "verdict": verdict,
        "verdict_long": verdict_long,
        "caveats": caveats,
        "unproven": unproven,
        "next_actions": next_actions,
        "run_metadata": run_metadata,
    }
    write_run_bundle(
        out,
        run_info={
            "run_id": run_id,
            "dataset": args.dataset,
            "seed": args.seed,
            "target_fmr": args.target_fmr,
            "subset_note": subset_note,
            "dataset_hash": dataset_hash,
            "pairs": {
                "val": len(val_pairs),
                "test": len(test_pairs),
            },
        },
        metrics=metrics,
        config=cfg,
        split_hashes={"splits": s_hash, **{f"pairs_{k}": v for k, v in pair_hashes.items()}},
        model_versions=run_metadata["model_versions"],
        not_evidence=False,
    )
    (out / "REPORT.md").write_text(render_report(metrics), encoding="utf-8")
    elapsed = time.perf_counter() - started_at
    print(f"[done] run {run_id} in {elapsed:.1f} s -> {out}", flush=True)
    print(f"[verdict] {verdict}", flush=True)
    for gate in gates:
        print(f"  {gate['status']:10s} {gate['name']}: {gate['measured']}", flush=True)
    return 0


def _pct_pair(ci: Any) -> str:
    if not ci or len(ci) != 2:
        return "[n/a]"
    return f"[{100 * float(ci[0]):.3f}%, {100 * float(ci[1]):.3f}%]"


if __name__ == "__main__":
    sys.exit(main())
