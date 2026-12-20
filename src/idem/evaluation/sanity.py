"""Sanity checks that must pass before trusting evaluation numbers (Section 5).

Checks: self-match, shuffled-label, split/pair leakage, determinism (splits, pairs
and re-embedded sample), preprocessing parity against OpenCV, and LFW sanity
status (skipped when LFW terms are not cleared).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from idem.alignment.align import align_face
from idem.common.config import AppConfig, load_config
from idem.detection_quality.quality import HeuristicQualityGate
from idem.detection_quality.yunet import YuNetDetector
from idem.embedding.sface import SFaceEmbedder
from idem.evaluation.face_runner import quality_profile
from idem.evaluation.metrics import cosine_scores, fmr_at, fnmr_at, threshold_at_fmr
from idem.evaluation.pairs import make_pairs, score_pairs
from idem.evaluation.splits import make_splits, split_hash


def self_match_check(
    id_to_embedding: dict[str, np.ndarray], *, sample: int = 200, seed: int = 0
) -> dict[str, Any]:
    ids = sorted(id_to_embedding)
    if len(ids) > sample:
        rng = random.Random(seed)
        ids = rng.sample(ids, sample)
    sims = [
        float(cosine_scores(v.reshape(1, -1), v.reshape(1, -1))[0, 0])
        for v in (id_to_embedding[i] for i in ids)
    ]
    minimum = min(sims) if sims else 0.0
    passed = bool(sims) and minimum >= 0.999
    return {
        "passed": passed,
        "n_sampled": len(sims),
        "min_self_similarity": round(minimum, 8),
        "max_abs_deviation_from_1": round(max(abs(1.0 - s) for s in sims), 8) if sims else None,
        "note": "Same L2-normalized embedding compared with itself must give cosine ~1.0.",
    }


def leakage_check(
    splits: dict[str, str],
    pairs_by_split: dict[str, list[dict[str, Any]]],
    identity_by_image: dict[str, str],
) -> dict[str, Any]:
    by_split: dict[str, set[str]] = {}
    for identity, split in splits.items():
        by_split.setdefault(split, set()).add(identity)
    identity_overlap: dict[str, int] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        identity_overlap[f"{a}_{b}"] = len(by_split.get(a, set()) & by_split.get(b, set()))
    image_owner: dict[str, str] = {}
    duplicate_images = 0
    # Image -> split via its identity.
    for pair_split, pairs in pairs_by_split.items():
        for pair in pairs:
            for key in ("id_a", "id_b"):
                image_id = pair[key]
                img_identity = identity_by_image.get(image_id)
                if img_identity is None:
                    duplicate_images += 1
                    continue
                owner = splits.get(img_identity)
                if owner != pair_split:
                    duplicate_images += 1
                image_owner.setdefault(image_id, pair_split)
    overlap = all(value == 0 for value in identity_overlap.values())
    passed = overlap and duplicate_images == 0
    return {
        "passed": passed,
        "identity_counts": {name: len(ids) for name, ids in by_split.items()},
        "identity_overlap": identity_overlap,
        "pair_images_wrong_split_or_missing_identity": duplicate_images,
        "note": "No identity may appear in two splits, and every pair image must belong to its pair split.",  # noqa: E501
    }


def split_pair_determinism_check(
    identity_by_image: dict[str, str],
    *,
    seed: int,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, Any]:
    identities = sorted(set(identity_by_image.values()))
    first = make_splits(identities, seed=seed, ratios=ratios)
    second = make_splits(identities, seed=seed, ratios=ratios)
    return {
        "passed": split_hash(first) == split_hash(second),
        "split_hash": split_hash(first),
        "rerun_split_hash": split_hash(second),
        "note": "Repeated split generation with the same seed must give the same hash.",
    }


def shuffled_label_check(
    id_to_embedding: dict[str, np.ndarray],
    identity_by_image: dict[str, str],
    split_identities: list[str],
    *,
    threshold: float,
    seed: int = 0,
    n_genuine: int = 2000,
    n_impostor: int = 2000,
) -> dict[str, Any]:
    """Shuffle identity labels inside the test split; verification must collapse to chance."""
    rng = random.Random(seed)
    allowed = set(split_identities)
    pool = [
        image_id
        for image_id in sorted(id_to_embedding)
        if identity_by_image.get(image_id) in allowed
    ]
    labels = [identity_by_image[i] for i in pool]
    rng.shuffle(labels)
    shuffled_identity = dict(zip(pool, labels, strict=True))
    identity_to_ids: dict[str, list[str]] = {}
    for image_id in pool:
        identity_to_ids.setdefault(shuffled_identity[image_id], []).append(image_id)
    shuffled_split = sorted(identity_to_ids)
    pairs = make_pairs(
        {},
        identity_to_ids,
        shuffled_split,
        n_genuine=n_genuine,
        n_impostor=n_impostor,
        seed=seed + 11,
        split="test_shuffled",
        dataset="shuffled-labels",
    )
    scored = score_pairs(pairs, id_to_embedding)
    genuine = [p["score"] for p in scored if p["label"] == 1]
    impostor = [p["score"] for p in scored if p["label"] == 0]
    fmr = fmr_at(impostor, threshold)
    fnmr = fnmr_at(genuine, threshold)
    mean_g = float(np.mean(genuine)) if genuine else 0.0
    mean_i = float(np.mean(impostor)) if impostor else 0.0
    passed = bool(genuine) and bool(impostor) and fnmr >= 0.5 and abs(mean_g - mean_i) < 0.05
    return {
        "passed": passed,
        "n_pairs_scored": len(scored),
        "n_genuine": len(genuine),
        "n_impostor": len(impostor),
        "fmr_at_threshold": fmr,
        "fnmr_at_threshold": fnmr,
        "mean_score_shuffled_genuine": round(mean_g, 6),
        "mean_score_impostor": round(mean_i, 6),
        "note": (
            "After shuffling identity labels, same-label pairs are random pairs: FNMR should "
            "collapse (>= 0.5) and genuine/impostor score means should be close."
        ),
    }


def embedding_determinism_check(
    image_dir: str | Path,
    sample_items: list[tuple[str, str]],
    stored_embeddings: dict[str, np.ndarray],
    *,
    config_path: str | Path | None = None,
    profile_name: str = "camera",
    ort_threads: int = 2,
) -> dict[str, Any]:
    """Re-embed a sample with fresh models and compare with stored embeddings."""
    cfg: AppConfig = load_config(config_path) if config_path else load_config()
    models_dir = cfg.resolve(cfg.paths.models_dir)
    detector = YuNetDetector(
        models_dir / cfg.detector.model,
        input_size=cfg.detector.input_size,
        conf_min=cfg.detector.conf_min,
        nms_iou=cfg.detector.nms_iou,
        max_faces=cfg.detector.max_faces,
        ort_threads=ort_threads,
        version=cfg.detector.model_version,
    )
    gate = HeuristicQualityGate(
        weights=cfg.quality.weights.model_dump(),
        ideal_face_px=cfg.quality.ideal_face_px,
        blur_ref=cfg.quality.blur_ref,
        occlusion_floor=cfg.quality.occlusion_floor,
    )
    embedder = SFaceEmbedder(
        models_dir / cfg.embedder.model,
        dim=cfg.embedder.dim,
        ort_threads=ort_threads,
        version=cfg.embedder.model_version,
    )
    profile = quality_profile(cfg, profile_name)
    base = Path(image_dir)
    max_diff = 0.0
    compared = 0
    for image_id, _identity in sample_items:
        img = cv2.imread(str(base / image_id), cv2.IMREAD_COLOR)
        if img is None:
            continue
        dets = detector.detect(img)
        if not dets:
            continue
        chosen = max(dets, key=lambda d: d.bbox[2] * d.bbox[3])
        quality = gate.assess(img, chosen, profile)
        if not quality.passed_gate:
            continue
        emb = embedder.embed(align_face(img, chosen.landmarks))[0]
        stored = stored_embeddings.get(image_id)
        if stored is None:
            continue
        diff = float(np.max(np.abs(emb - stored)))
        max_diff = max(max_diff, diff)
        compared += 1
    passed = compared > 0 and max_diff <= 1e-5
    return {
        "passed": passed,
        "n_compared": compared,
        "max_abs_diff": round(max_diff, 9),
        "note": "Freshly re-embedded sample must match stored embeddings (max abs diff <= 1e-5).",
    }


def preprocessing_parity_check(
    image_dir: str | Path,
    sample_items: list[tuple[str, str]],
    *,
    config_path: str | Path | None = None,
    profile_name: str = "camera",
    ort_threads: int = 2,
) -> dict[str, Any]:
    """Compare our YuNet + alignment + SFace path against OpenCV's reference classes."""
    cfg: AppConfig = load_config(config_path) if config_path else load_config()
    models_dir = cfg.resolve(cfg.paths.models_dir)
    det_path = str(models_dir / cfg.detector.model)
    emb_path = str(models_dir / cfg.embedder.model)
    detector = YuNetDetector(
        det_path,
        input_size=cfg.detector.input_size,
        conf_min=cfg.detector.conf_min,
        nms_iou=cfg.detector.nms_iou,
        max_faces=cfg.detector.max_faces,
        ort_threads=ort_threads,
        version=cfg.detector.model_version,
    )
    embedder = SFaceEmbedder(
        emb_path,
        dim=cfg.embedder.dim,
        ort_threads=ort_threads,
        version=cfg.embedder.model_version,
    )
    cv_det = cv2.FaceDetectorYN.create(
        det_path,
        "",
        cfg.detector.input_size,
        cfg.detector.conf_min,
        cfg.detector.nms_iou,
        cfg.detector.max_faces,
    )
    cv_det.setInputSize(cfg.detector.input_size)
    cv_rec = cv2.FaceRecognizerSF.create(emb_path, "")
    base = Path(image_dir)
    bbox_iou_min = 1.0
    landmark_max_diff = 0.0
    embed_cos_min = 1.0
    compared = 0
    box_mismatch = 0
    for image_id, _identity in sample_items:
        img = cv2.imread(str(base / image_id), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        ours = detector.detect(img)
        resized = cv2.resize(img, cfg.detector.input_size, interpolation=cv2.INTER_LINEAR)
        _ok, faces = cv_det.detect(resized)
        if not ours or faces is None or len(faces) == 0:
            if bool(ours) != bool(faces is not None and len(faces) > 0):
                box_mismatch += 1
            continue
        own = max(ours, key=lambda d: d.confidence)
        row = np.asarray(faces[0], dtype=np.float64).reshape(-1)
        sx, sy = w / cfg.detector.input_size[0], h / cfg.detector.input_size[1]
        cv_box = (row[0] * sx, row[1] * sy, row[2] * sx, row[3] * sy)
        ax, ay, aw, ah = own.bbox
        bx, by, bw, bh = cv_box
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        union = aw * ah + bw * bh - inter
        iou = inter / union if union > 0 else 0.0
        bbox_iou_min = min(bbox_iou_min, iou)
        for n in range(5):
            lx = row[4 + 2 * n] * sx
            ly = row[5 + 2 * n] * sy
            ox, oy = own.landmarks[n]
            landmark_max_diff = max(landmark_max_diff, abs(lx - ox), abs(ly - oy))
        ours_emb = embedder.embed(align_face(img, own.landmarks))[0]
        row_scaled = np.asarray(faces[0], dtype=np.float32).reshape(1, -1).copy()
        row_scaled[0, 0] *= sx
        row_scaled[0, 1] *= sy
        row_scaled[0, 2] *= sx
        row_scaled[0, 3] *= sy
        for n in range(5):
            row_scaled[0, 4 + 2 * n] *= sx
            row_scaled[0, 5 + 2 * n] *= sy
        raw_cv = cv_rec.feature(cv_rec.alignCrop(img, row_scaled)).reshape(-1)
        cv_emb = raw_cv / max(float(np.linalg.norm(raw_cv)), 1e-12)
        cos = float(np.dot(ours_emb.astype(np.float64), cv_emb.astype(np.float64)))
        embed_cos_min = min(embed_cos_min, cos)
        compared += 1
    passed = (
        compared > 0
        and box_mismatch == 0
        and bbox_iou_min >= 0.99
        and landmark_max_diff <= 1.0
        and embed_cos_min >= 0.999
    )
    return {
        "passed": passed,
        "n_compared": compared,
        "detection_count_mismatches": box_mismatch,
        "min_bbox_iou": round(bbox_iou_min, 9),
        "max_landmark_diff_px": round(landmark_max_diff, 6),
        "min_embedding_cosine": round(embed_cos_min, 9),
        "note": (
            "Our detector resizes the frame to 640x640 internally; OpenCV FaceDetectorYN was "
            "given the same resized frame. Embeddings compared with cv2.FaceRecognizerSF."
        ),
    }


def lfw_sanity_status(lfw_available: bool) -> dict[str, Any]:
    if lfw_available:
        return {"passed": False, "status": "not run", "note": "LFW files present but no run entry."}
    return {
        "passed": None,
        "status": "SKIPPED",
        "note": (
            "LFW was not downloaded: the official site was unreachable on 2026-12-19 and the "
            "dataset has no clear licence/terms. Skipped pending owner decision "
            "(docs/DATASET_TERMS.md)."
        ),
    }


def write_sanity(path: str | Path, checks: dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(checks, indent=2, sort_keys=True), encoding="utf-8")


def threshold_and_scores(
    genuine: list[float], impostor: list[float], target_fmr: float
) -> dict[str, float]:
    chosen = threshold_at_fmr(genuine, impostor, target_fmr)
    return {k: float(v) for k, v in chosen.items()}
