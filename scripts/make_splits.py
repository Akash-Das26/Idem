"""Create seeded identity-disjoint splits and verification pairs from an embeddings .npz.

Expected .npz keys: embeddings (N, d), identities (N,), image_ids (N,).
Example:
    python scripts/make_splits.py --npz data/embeddings.npz --out eval/splits/celeba \
        --seed 0 --n-genuine 6000 --n-impostor 6000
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

from idem.evaluation.pairs import make_pairs, write_pairs  # noqa: E402
from idem.evaluation.splits import make_splits, write_splits  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", required=True)
    parser.add_argument("--out", required=True, help="output prefix (no extension)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-genuine", type=int, default=6000)
    parser.add_argument("--n-impostor", type=int, default=6000)
    parser.add_argument("--dataset", default="unknown")
    args = parser.parse_args(argv)

    data = np.load(args.npz, allow_pickle=False)
    identities = [str(v) for v in data["identities"].tolist()]
    image_ids = [str(v) for v in data["image_ids"].tolist()]
    if len(identities) != len(image_ids):
        raise SystemExit("identities and image_ids must have the same length")
    identity_to_ids: dict[str, list[str]] = {}
    for image_id, identity in zip(image_ids, identities, strict=True):
        identity_to_ids.setdefault(identity, []).append(image_id)

    splits = make_splits(sorted(identity_to_ids), seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    h = write_splits(
        out.with_suffix(".splits.json"), splits, {"seed": args.seed, "dataset": args.dataset}
    )
    for split in ("train", "val", "test"):
        split_ids = [i for i, s in splits.items() if s == split]
        pairs = make_pairs(
            {},
            identity_to_ids,
            split_ids,
            n_genuine=args.n_genuine if split != "train" else 0,
            n_impostor=args.n_impostor if split != "train" else 0,
            seed=args.seed + {"train": 0, "val": 1, "test": 2}[split],
            split=split,
            dataset=args.dataset,
        )
        write_pairs(out.with_suffix(f".{split}.pairs.jsonl"), pairs)
    print(json.dumps({"split_hash": h, "identities": len(identity_to_ids)}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
