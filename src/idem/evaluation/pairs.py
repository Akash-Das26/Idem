"""Verification/open-set pair construction and scoring (deterministic, seeded)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from idem.evaluation.metrics import cosine_scores


def make_pairs(
    id_to_embedding: dict[str, np.ndarray],
    identity_to_ids: dict[str, list[str]],
    split_identities: list[str],
    *,
    n_genuine: int,
    n_impostor: int,
    seed: int = 0,
    split: str = "val",
    dataset: str = "unknown",
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cover = [i for i in split_identities if len(identity_to_ids.get(i, [])) >= 2]
    genuine: list[dict[str, Any]] = []
    attempts = 0
    while len(genuine) < n_genuine and cover and attempts < n_genuine * 20:
        attempts += 1
        identity = cover[rng.randrange(len(cover))]
        ids = identity_to_ids[identity]
        a, b = rng.sample(ids, 2)
        if a == b:
            continue
        genuine.append(
            {
                "id_a": a,
                "id_b": b,
                "identity_a": identity,
                "identity_b": identity,
                "label": 1,
                "split": split,
                "dataset": dataset,
            }
        )
    impostor: list[dict[str, Any]] = []
    all_ids = [i for i in split_identities if identity_to_ids.get(i)]
    attempts = 0
    while len(impostor) < n_impostor and len(all_ids) >= 2 and attempts < n_impostor * 20:
        attempts += 1
        ia, ib = rng.sample(all_ids, 2)
        if ia == ib:
            continue
        a = identity_to_ids[ia][rng.randrange(len(identity_to_ids[ia]))]
        b = identity_to_ids[ib][rng.randrange(len(identity_to_ids[ib]))]
        impostor.append(
            {
                "id_a": a,
                "id_b": b,
                "identity_a": ia,
                "identity_b": ib,
                "label": 0,
                "split": split,
                "dataset": dataset,
            }
        )
    return genuine + impostor


def score_pairs(
    pairs: list[dict[str, Any]], id_to_embedding: dict[str, np.ndarray]
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for pair in pairs:
        va = id_to_embedding.get(pair["id_a"])
        vb = id_to_embedding.get(pair["id_b"])
        if va is None or vb is None:
            continue
        score = float(cosine_scores(va.reshape(1, -1), vb.reshape(1, -1))[0, 0])
        scored.append({**pair, "score": score})
    return scored


def write_pairs(path: str | Path, pairs: list[dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(pair, sort_keys=True) + "\n")


def read_pairs(path: str | Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_gallery_probes(
    id_to_embedding: dict[str, np.ndarray],
    identity_to_ids: dict[str, list[str]],
    split_identities: list[str],
    *,
    gallery_per_identity: int = 1,
    seed: int = 0,
    n_gallery_identities: int | None = None,
) -> dict[str, Any]:
    """Open-set gallery/probe split: first N ids enrolled, remaining ids are probes.

    Returns gallery embeddings and probe rows with 'identity' (None for unknown probes).
    """
    rng = random.Random(seed)
    identities = [i for i in split_identities if len(identity_to_ids.get(i, [])) >= 2]
    rng.shuffle(identities)
    if n_gallery_identities is not None:
        gallery_ids = identities[:n_gallery_identities]
        unknown_ids = identities[n_gallery_identities:]
    else:
        gallery_ids = identities
        unknown_ids = []
    gallery: dict[str, list[np.ndarray]] = {}
    gallery_ids_enrolled: dict[str, list[str]] = {}
    probes: list[dict[str, Any]] = []
    for identity in gallery_ids:
        ids = list(identity_to_ids[identity])
        rng.shuffle(ids)
        enrolled = ids[:gallery_per_identity]
        gallery[identity] = [id_to_embedding[i] for i in enrolled]
        gallery_ids_enrolled[identity] = enrolled
        for probe_id in ids[gallery_per_identity:]:
            probes.append({"identity": identity, "id": probe_id, "known": True})
    for identity in unknown_ids:
        ids = list(identity_to_ids[identity])
        rng.shuffle(ids)
        for probe_id in ids[: max(1, len(ids) // 2)]:
            probes.append(
                {"identity": None, "id": probe_id, "known": False, "true_identity": identity}
            )
    return {
        "gallery": gallery,
        "gallery_ids": gallery_ids_enrolled,
        "probes": probes,
    }


def evaluate_gallery_probes(
    gallery: dict[str, list[np.ndarray]],
    probes: list[dict[str, Any]],
    id_to_embedding: dict[str, np.ndarray],
    *,
    k: int = 5,
) -> dict[str, Any]:
    ident_vectors: dict[str, np.ndarray] = {}
    for identity, vectors in gallery.items():
        ident_vectors[identity] = np.mean(np.stack(vectors), axis=0)
    identities = list(ident_vectors)
    if identities:
        matrix = np.stack([ident_vectors[i] for i in identities])
    else:
        matrix = np.zeros((0, 1), dtype=np.float32)
    probe_rows: list[dict[str, Any]] = []
    for probe in probes:
        q = id_to_embedding[probe["id"]]
        if identities:
            scores = cosine_scores(q.reshape(1, -1), matrix)[0]
            order = np.argsort(-scores)
            ranked = [identities[int(i)] for i in order[:k]]
            ranked_scores = [float(scores[int(i)]) for i in order[:k]]
            best_ident = identities[int(order[0])]
            best_score = float(scores[int(order[0])])
            second_ident = identities[int(order[1])] if len(order) > 1 else None
            second_score = float(scores[int(order[1])]) if len(order) > 1 else None
        else:
            ranked, ranked_scores, best_ident, best_score = [], [], None, -1.0
            second_ident, second_score = None, None
        probe_rows.append(
            {
                **probe,
                "ranked": ranked,
                "ranked_scores": ranked_scores,
                "best_identity": best_ident,
                "best_score": best_score,
                "second_identity": second_ident,
                "second_score": second_score,
            }
        )
    return {"probes": probe_rows, "identities": identities, "gallery_size": len(identities)}
