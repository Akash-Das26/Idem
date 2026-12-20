"""Run verification/open-set evaluation from an embeddings .npz, or a synthetic self-test.

Examples:
    python scripts/run_eval.py --npz data/embeddings.npz --out eval/results/celeba \
        --model-version sface-2021dec@0ba9fbfa --dataset celeba
    python scripts/run_eval.py --synthetic-demo --out eval/results/synthetic-harness

Calibration uses the validation split only. The test split is opened once here.
--synthetic-demo uses random synthetic embeddings to exercise the harness; its
report is labelled "not evidence".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.common.config import load_config  # noqa: E402
from idem.evaluation.calibration import calibrate, roc_summary, write_calibration  # noqa: E402
from idem.evaluation.metrics import (  # noqa: E402
    dir_at_far,
    fmr_fnmr_with_ci,
    rank_k_accuracy,
)
from idem.evaluation.pairs import (  # noqa: E402
    build_gallery_probes,
    evaluate_gallery_probes,
    make_pairs,
    score_pairs,
)
from idem.evaluation.report import write_run_bundle  # noqa: E402
from idem.evaluation.splits import make_splits, split_hash, write_splits  # noqa: E402


def synthetic_embeddings(
    n_identities: int = 120, images_per_identity: int = 5, dim: int = 128, seed: int = 0
) -> tuple[np.ndarray, list[str], list[str]]:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_identities, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    vectors, identities, image_ids = [], [], []
    for i in range(n_identities):
        for j in range(images_per_identity):
            v = centers[i] + rng.standard_normal(dim).astype(np.float32) * 0.08
            v /= np.linalg.norm(v)
            vectors.append(v)
            identities.append(f"syn-{i:04d}")
            image_ids.append(f"syn-{i:04d}-{j:02d}")
    return np.stack(vectors), identities, image_ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", default=None)
    parser.add_argument("--synthetic-demo", action="store_true")
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target-fmr", type=float, default=1e-3)
    parser.add_argument("--n-genuine", type=int, default=6000)
    parser.add_argument("--n-impostor", type=int, default=6000)
    parser.add_argument("--model-version", default="unknown")
    parser.add_argument("--dataset", default="unknown")
    args = parser.parse_args(argv)

    not_evidence = bool(args.synthetic_demo)
    if args.synthetic_demo:
        embeddings, identities, image_ids = synthetic_embeddings(seed=args.seed)
        model_version = (
            args.model_version if args.model_version != "unknown" else "synthetic-harness-0.1.0"
        )
        dataset = "synthetic-harness"
    else:
        if not args.npz:
            raise SystemExit("give --npz PATH or --synthetic-demo")
        data = np.load(args.npz, allow_pickle=False)
        for key in ("embeddings", "identities", "image_ids"):
            if key not in data:
                raise SystemExit(f"npz is missing required array: {key}")
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        identities = [str(v) for v in data["identities"].tolist()]
        image_ids = [str(v) for v in data["image_ids"].tolist()]
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise SystemExit("embeddings must be a non-empty 2D array")
        if not (len(identities) == len(image_ids) == embeddings.shape[0]):
            raise SystemExit(
                "embeddings, identities and image_ids must have the same length "
                f"(got {embeddings.shape[0]}, {len(identities)}, {len(image_ids)})"
            )
        if len(set(image_ids)) != len(image_ids):
            raise SystemExit("image_ids must be unique")
        if not np.all(np.isfinite(embeddings)):
            raise SystemExit("embeddings contain NaN or infinite values")
        model_version = args.model_version
        dataset = args.dataset
    if model_version.startswith("stub-"):
        raise SystemExit("stub models cannot be evaluated as evidence; use --synthetic-demo")

    id_to_embedding = {image_id: embeddings[i] for i, image_id in enumerate(image_ids)}
    identity_to_ids: dict[str, list[str]] = {}
    for image_id, identity in zip(image_ids, identities, strict=True):
        identity_to_ids.setdefault(identity, []).append(image_id)

    splits = make_splits(sorted(identity_to_ids), seed=args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s_hash = write_splits(out / "splits.json", splits, {"seed": args.seed, "dataset": dataset})
    val_ids = [i for i, s in splits.items() if s == "val"]
    test_ids = [i for i, s in splits.items() if s == "test"]
    if len(val_ids) < 2 or len(test_ids) < 2:
        raise SystemExit(
            "not enough identities for validation/test verification pairs "
            f"(val={len(val_ids)}, test={len(test_ids)}); need at least 2 in each split"
        )

    val_pairs = score_pairs(
        make_pairs(
            {},
            identity_to_ids,
            val_ids,
            n_genuine=args.n_genuine,
            n_impostor=args.n_impostor,
            seed=args.seed + 1,
            split="val",
            dataset=dataset,
        ),
        id_to_embedding,
    )
    val_genuine = [p["score"] for p in val_pairs if p["label"] == 1]
    val_impostor = [p["score"] for p in val_pairs if p["label"] == 0]
    calibration = calibrate(
        val_genuine,
        val_impostor,
        target_fmr=args.target_fmr,
        dataset_hash=split_hash(splits),
        split_hash=s_hash,
        model_version=model_version,
    )
    write_calibration(out / "calibration.json", calibration)
    threshold = calibration["threshold"]

    test_pairs = score_pairs(
        make_pairs(
            {},
            identity_to_ids,
            test_ids,
            n_genuine=args.n_genuine,
            n_impostor=args.n_impostor,
            seed=args.seed + 2,
            split="test",
            dataset=dataset,
        ),
        id_to_embedding,
    )
    test_genuine = [p for p in test_pairs if p["label"] == 1]
    test_impostor = [p for p in test_pairs if p["label"] == 0]
    verification = fmr_fnmr_with_ci(test_genuine, test_impostor, threshold, seed=args.seed)
    roc = roc_summary([p["score"] for p in test_genuine], [p["score"] for p in test_impostor])

    gallery_probes = build_gallery_probes(
        id_to_embedding,
        identity_to_ids,
        test_ids,
        gallery_per_identity=1,
        seed=args.seed + 3,
        n_gallery_identities=max(1, int(len(test_ids) * 0.8)),
    )
    gp = evaluate_gallery_probes(
        gallery_probes["gallery"], gallery_probes["probes"], id_to_embedding, k=5
    )
    known = [p for p in gp["probes"] if p["known"]]
    unknown = [p for p in gp["probes"] if not p["known"]]
    rank = rank_k_accuracy(known, k_values=(1, 5))
    dir_far = dir_at_far(
        [
            {
                "identity": p["identity"],
                "best_identity": p["best_identity"],
                "best_score": p["best_score"],
            }
            for p in known
        ],
        [p["best_score"] for p in unknown],
    )

    metrics = {
        "dataset": dataset,
        "not_evidence": not_evidence,
        "evidence_label": "not evidence" if not_evidence else "measured run",
        "model_version": model_version,
        "calibration_id": calibration["calibration_id"],
        "threshold": threshold,
        "margin": calibration["margin"],
        "verification": verification,
        "roc": roc,
        "open_set": {
            "rank": rank,
            "dir_at_far": dir_far,
            "gallery_identities": gp["gallery_size"],
            "known_probes": len(known),
            "unknown_probes": len(unknown),
        },
        "split_counts": {
            "train": sum(1 for s in splits.values() if s == "train"),
            "val": len(val_ids),
            "test": len(test_ids),
        },
    }
    write_run_bundle(
        out,
        run_info={"seed": args.seed, "target_fmr": args.target_fmr, "dataset": dataset},
        metrics=metrics,
        config=load_config(),
        split_hashes={"splits": s_hash},
        model_versions={"embedder": model_version},
        not_evidence=not_evidence,
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
