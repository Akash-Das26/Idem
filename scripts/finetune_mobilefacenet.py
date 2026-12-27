"""Resumable MobileFaceNet + ArcFace training on cloud GPU (BLOCKED_ON_USER).

Trigger: the Stage-1 baseline missed the primary accuracy gate on CelebA
(FNMR@FMR=1e-3 = 10.23% vs <= 5%; see eval/results/celeba-full10177-v1/REPORT.md).
This script is remedy step 4 of the evaluation instructions. It must NOT be run
until (a) the project owner approves GPU training on the licensed dataset and
(b) a GPU runtime (Colab/Kaggle T4) is available. Local CPU/time budget was not
used for training and no trained weights exist yet.

Training mode: the network starts from random weights by default. This is
training from scratch, not a fine-tune. `--init-weights` optionally loads a
licence-screened pretrained state dict (record the licence with
`--init-weights-license`); the mode used is recorded in the checkpoint and
train_summary.json.

What it does:
1. Reads an identity-disjoint split file (eval/splits/*.splits.json).
2. Aligns train/val/test images to 112x112 with YuNet + the repo's 5-point
   alignment and caches the crops under a gitignored data/ folder (resumable:
   existing crops are skipped).
3. Trains a MobileFaceNet-style embedder (128-d L2-normalized output) with
   ArcFace loss (scale 64, margin 0.5). The model takes RGB float32 in [0, 255]
   and divides by 255 internally, so it matches the existing SFaceEmbedder
   preprocessing contract (RGB, no mean subtraction) and can be dropped in as a
   new model_version after parity checks.
4. Saves `last.pt` / `best.pt` atomically every N steps and each epoch with
   model, ArcFace head, optimizer, scheduler, epoch completion flag, batch
   position, global step, best validation FNMR, stale-epoch count and RNG states.
   `--resume` continues a mid-epoch checkpoint in the same epoch after the
   completed batches, or starts the next epoch after an epoch-end checkpoint.
   `--max-hours` or Ctrl+C stops safely at the end of a step and leaves a
   resumable checkpoint (for free Colab/Kaggle session limits).
5. Early stopping uses validation FNMR at FMR=1e-3 (lower is better), never test.
6. Exports `model.onnx`, val/test embeddings `.npz` (for calibration without a
   GPU) and a JSON summary with validation metrics and the training mode.

Example (cloud GPU, after approval):
    python scripts/finetune_mobilefacenet.py \
        --splits eval/splits/celeba_subset2000-v1.splits.json \
        --images-dir data/celeba/img_align_celeba/img_align_celeba \
        --identities data/celeba/Anno/identity_CelebA.txt \
        --checkpoint-dir /content/drive/MyDrive/idem_finetune/checkpoints \
        --out-dir data/finetune/celeba-mobilefacenet \
        --epochs 20 --batch-size 64 --workers 4 --resume --max-hours 2

Requires `requirements-train.txt` (torch/onnx) in addition to the runtime deps.
No images, embeddings, checkpoints or secrets are written under git-tracked
paths, and no images or weights may be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.alignment.align import align_face  # noqa: E402
from idem.common.config import load_config  # noqa: E402
from idem.detection_quality.base import as_bgr  # noqa: E402
from idem.detection_quality.yunet import YuNetDetector  # noqa: E402
from idem.evaluation.face_runner import load_identity_map  # noqa: E402
from idem.evaluation.metrics import threshold_at_fmr  # noqa: E402
from idem.evaluation.pairs import make_pairs  # noqa: E402
from idem.evaluation.splits import read_splits  # noqa: E402
from idem.training.state import (  # noqa: E402
    CHECKPOINT_VERSION,
    batches_per_epoch,
    epoch_order,
    plan_resume,
    update_early_stopping,
)

INPUT_SIZE = 112


def _log(message: str) -> None:
    print(f"[finetune] {message}", flush=True)


def _check_out_dir(path: Path, label: str) -> None:
    resolved = path.resolve()
    if ROOT in resolved.parents:
        rel = resolved.relative_to(ROOT)
        if not rel.parts or rel.parts[0] not in ("data", "artifacts"):
            raise SystemExit(f"{label} must be under gitignored data/ or artifacts/ (got {rel})")


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MobileFaceNet(nn.Module):
    """Compact MobileFaceNet-style backbone producing a 128-d L2-normalized vector."""

    def __init__(self, embed_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.PReLU(64),
        )
        stages = [
            (64, 64, 1),
            (64, 128, 2),
            (128, 128, 1),
            (128, 256, 2),
            (256, 256, 1),
            (256, 512, 2),
            (512, 512, 1),
        ]
        blocks: list[nn.Module] = []
        in_ch = 64
        for out_ch, _out, stride in stages:
            blocks.append(self._block(in_ch, out_ch, stride))
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.gdconv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=7, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.PReLU(in_ch),
        )
        self.fc = nn.Linear(in_ch, embed_dim)
        self.bn = nn.BatchNorm1d(embed_dim)

    @staticmethod
    def _block(in_ch: int, out_ch: int, stride: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.PReLU(in_ch),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.PReLU(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x / 255.0
        x = self.stem(x)
        x = self.blocks(x)
        x = self.gdconv(x)
        x = x.mean(dim=(2, 3))
        x = self.fc(x)
        x = self.bn(x)
        out: torch.Tensor = F.normalize(x, p=2, dim=1)
        return out


class ArcFace(nn.Module):
    def __init__(self, num_classes: int, embed_dim: int, scale: float = 64.0, margin: float = 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings, dim=1), F.normalize(self.weight, dim=1))
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta = torch.acos(cosine)
        target_logits = torch.cos(theta + self.margin)
        logits = cosine * self.scale
        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).float()
        logits = logits * (1.0 - one_hot) + target_logits * one_hot * self.scale
        return F.cross_entropy(logits, labels)


class AlignedDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        entries: list[dict[str, Any]],
        label_map: dict[str, int],
        augment: bool,
        seed: int = 0,
    ):
        self.entries = entries
        self.label_map = label_map
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _should_flip(self, entry: dict[str, Any]) -> bool:
        token = f"{self.seed}:{self.epoch}:{entry['image_id']}".encode()
        return hashlib.blake2b(token, digest_size=1).digest()[0] < 128

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        entry = self.entries[index]
        image = cv2.imread(entry["cache_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"cannot read cached crop: {entry['cache_path']}")
        if self.augment and self._should_flip(entry):
            image = cv2.flip(image, 1)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
        return tensor, self.label_map[entry["identity"]]


def _prepare_cache(
    *,
    splits: dict[str, str],
    identity_map: dict[str, str],
    images_dir: Path,
    cache_dir: Path,
    splits_to_use: tuple[str, ...],
    max_identities: int,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    """Align images to 112x112 and cache them as JPEGs (resumable, skip existing)."""
    _check_out_dir(cache_dir, "cache dir")
    cfg = load_config()
    models_dir = cfg.resolve(cfg.paths.models_dir)
    detector = YuNetDetector(
        models_dir / cfg.detector.model,
        input_size=cfg.detector.input_size,
        conf_min=cfg.detector.conf_min,
        nms_iou=cfg.detector.nms_iou,
        max_faces=cfg.detector.max_faces,
        ort_threads=1,
        version=cfg.detector.model_version,
    )
    selected: list[str] = []
    for split in splits_to_use:
        identities = sorted(i for i, s in splits.items() if s == split)
        if max_identities and len(identities) > max_identities:
            rng = random.Random(seed)
            identities = sorted(rng.sample(identities, max_identities))
        selected.extend(identities)
    selected_set = set(selected)
    by_identity: dict[str, list[str]] = {}
    for image_id, identity in sorted(identity_map.items()):
        if identity in selected_set:
            by_identity.setdefault(identity, []).append(image_id)
    manifest: dict[str, list[dict[str, Any]]] = {split: [] for split in splits_to_use}
    skipped = 0
    processed = 0
    for identity in sorted(selected_set):
        split = splits[identity]
        for image_id in by_identity.get(identity, []):
            target = cache_dir / split / identity / f"{Path(image_id).stem}.jpg"
            record = {
                "image_id": image_id,
                "identity": identity,
                "split": split,
                "cache_path": str(target),
            }
            if target.exists():
                manifest[split].append(record)
                continue
            image = cv2.imread(str(images_dir / image_id), cv2.IMREAD_COLOR)
            if image is None:
                skipped += 1
                continue
            detections = detector.detect(as_bgr(image))
            if not detections:
                skipped += 1
                continue
            chosen = max(detections, key=lambda d: d.bbox[2] * d.bbox[3])
            try:
                aligned = align_face(image, chosen.landmarks)
            except ValueError:
                skipped += 1
                continue
            aligned = cv2.resize(aligned, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), aligned, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            manifest[split].append(record)
            processed += 1
            if processed % 1000 == 0:
                _log(f"cached {processed} aligned crops (skipped {skipped})")
    stats = {
        split: {
            "images": len(entries),
            "identities": len({entry["identity"] for entry in entries}),
        }
        for split, entries in manifest.items()
    }
    stats["skipped_no_face_or_error"] = skipped
    (cache_dir / "cache_manifest.json").write_text(
        json.dumps({"stats": stats, "entries": manifest}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    _log(f"cache ready: {stats}")
    return manifest


@torch.no_grad()
def _embed_entries(
    model: nn.Module,
    entries: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, np.ndarray]:
    model.eval()
    vectors: dict[str, np.ndarray] = {}
    for start in range(0, len(entries), batch_size):
        batch = entries[start : start + batch_size]
        arrays = []
        valid: list[dict[str, Any]] = []
        for entry in batch:
            image = cv2.imread(entry["cache_path"], cv2.IMREAD_COLOR)
            if image is None:
                continue
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
            arrays.append(np.ascontiguousarray(rgb.transpose(2, 0, 1)))
            valid.append(entry)
        if not arrays:
            continue
        x = torch.from_numpy(np.stack(arrays)).to(device)
        out = model(x).cpu().numpy()
        for entry, vector in zip(valid, out, strict=True):
            vectors[entry["image_id"]] = np.asarray(vector, dtype=np.float32)
    return vectors


def _validate(
    model: nn.Module,
    val_entries: list[dict[str, Any]],
    device: torch.device,
    *,
    seed: int,
    n_pairs: int,
    target_fmr: float,
) -> dict[str, Any]:
    vectors = _embed_entries(model, val_entries, device)
    identity_to_ids: dict[str, list[str]] = {}
    for entry in val_entries:
        if entry["image_id"] in vectors:
            identity_to_ids.setdefault(entry["identity"], []).append(entry["image_id"])
    identities = sorted(identity_to_ids)
    if len(identities) < 2:
        return {"fnmr_at_fmr_1e-3": 1.0, "threshold": 1.0, "achieved_fmr": 0.0, "pairs": 0}
    pairs = make_pairs(
        {},
        identity_to_ids,
        identities,
        n_genuine=n_pairs,
        n_impostor=n_pairs,
        seed=seed + 101,
        split="val",
        dataset="finetune-val",
    )
    genuine: list[float] = []
    impostor: list[float] = []
    for pair in pairs:
        va = vectors.get(pair["id_a"])
        vb = vectors.get(pair["id_b"])
        if va is None or vb is None:
            continue
        score = float(np.dot(va, vb))
        (genuine if pair["label"] == 1 else impostor).append(score)
    if not genuine or not impostor:
        return {"fnmr_at_fmr_1e-3": 1.0, "threshold": 1.0, "achieved_fmr": 0.0, "pairs": 0}
    chosen = threshold_at_fmr(genuine, impostor, target_fmr)
    return {
        "fnmr_at_fmr_1e-3": float(chosen["fnmr"]),
        "threshold": float(chosen["threshold"]),
        "achieved_fmr": float(chosen["fmr"]),
        "pairs": len(genuine) + len(impostor),
    }


def _export_onnx(model: nn.Module, path: Path) -> dict[str, Any]:
    model_cpu = model.to("cpu").eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32) * 255.0
    export_kwargs: dict[str, Any] = {
        "input_names": ["input"],
        "output_names": ["embedding"],
        "opset_version": 13,
        "dynamic_axes": {"input": {0: "batch"}, "embedding": {0: "batch"}},
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # Legacy TorchScript exporter: stable opset 13 output without onnxscript.
        export_kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, dummy, str(path), **export_kwargs)
    parity: dict[str, Any] = {"onnx_path": str(path), "opset": 13, "input": "RGB float32 0..255"}
    try:
        import onnxruntime as ort

        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        probe = torch.rand(2, 3, INPUT_SIZE, INPUT_SIZE) * 255.0
        with torch.no_grad():
            torch_out = model_cpu(probe).numpy()
        onnx_out = session.run(None, {session.get_inputs()[0].name: probe.numpy()})[0]
        cosines = [float(np.dot(torch_out[i], onnx_out[i])) for i in range(torch_out.shape[0])]
        parity["min_cosine_torch_vs_onnx"] = round(min(cosines), 8)
        parity["parity_passed"] = min(cosines) >= 0.999
    except Exception as exc:  # noqa: BLE001 - optional parity check
        parity["parity_error"] = str(exc)
    return parity


def _save_embeddings(
    model: nn.Module,
    manifest: dict[str, list[dict[str, Any]]],
    device: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    model = model.to(device)
    saved: dict[str, Any] = {}
    for split in ("val", "test"):
        entries = manifest.get(split, [])
        if not entries:
            continue
        vectors = _embed_entries(model, entries, device)
        ids = [entry["image_id"] for entry in entries if entry["image_id"] in vectors]
        if not ids:
            continue
        emb = np.stack([vectors[i] for i in ids]).astype(np.float32)
        identities = np.asarray(
            [{entry["image_id"]: entry["identity"] for entry in entries}[i] for i in ids],
            dtype=str,
        )
        path = out_dir / f"embeddings_{split}.npz"
        np.savez(path, embeddings=emb, identities=identities, image_ids=np.asarray(ids, dtype=str))
        saved[split] = {"path": str(path), "images": len(ids), "dim": int(emb.shape[1])}
    return saved


def train(args: argparse.Namespace) -> int:
    started = time.time()
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "no GPU detected. Training needs a cloud GPU (Colab/Kaggle T4); pass "
            "--allow-cpu only for a tiny smoke test."
        )
    splits_path = Path(args.splits)
    if not splits_path.is_absolute():
        splits_path = ROOT / splits_path
    splits = read_splits(splits_path)
    identity_path = Path(args.identities)
    if not identity_path.is_absolute():
        identity_path = ROOT / identity_path
    identity_map = load_identity_map(identity_path)
    images_dir = Path(args.images_dir)
    if not images_dir.is_absolute():
        images_dir = ROOT / images_dir
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = ROOT / checkpoint_dir
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    _check_out_dir(checkpoint_dir, "checkpoint dir")
    _check_out_dir(out_dir, "output dir")
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    manifest = _prepare_cache(
        splits=splits,
        identity_map=identity_map,
        images_dir=images_dir,
        cache_dir=cache_dir,
        splits_to_use=("train", "val", "test"),
        max_identities=args.max_identities,
        seed=seed,
    )
    train_entries = manifest["train"]
    val_entries = manifest["val"]
    train_identities = sorted({entry["identity"] for entry in train_entries})
    label_map = {identity: index for index, identity in enumerate(train_identities)}
    if len(train_identities) < 2:
        raise SystemExit("need at least 2 train identities with cached crops")
    if args.batch_size < 2:
        raise SystemExit("--batch-size must be at least 2 (BatchNorm needs more than 1 sample)")
    if len(train_entries) < args.batch_size:
        raise SystemExit(
            f"need at least --batch-size={args.batch_size} train images with cached crops "
            f"(got {len(train_entries)}); lower --batch-size or use more identities"
        )
    _log(
        f"device={device} train_images={len(train_entries)} train_ids={len(train_identities)} "
        f"val_images={len(val_entries)}"
    )

    init_path: Path | None = None
    init_sha256: str | None = None
    init_license: str | None = None
    if args.init_weights:
        init_path = Path(args.init_weights)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        _check_out_dir(init_path, "init weights")
        if not init_path.is_file():
            raise SystemExit(f"init weights not found: {init_path}")
        if not args.init_weights_license or not str(args.init_weights_license).strip():
            raise SystemExit(
                "--init-weights requires --init-weights-license so the licence screen is recorded"
            )
        init_sha256 = _sha256_file(init_path)
        init_license = str(args.init_weights_license).strip()
        init_mode = "pretrained"
    else:
        if args.init_weights_license:
            raise SystemExit("--init-weights-license requires --init-weights")
        init_mode = "scratch"

    model = MobileFaceNet(embed_dim=args.embed_dim).to(device)
    if init_path is not None:
        try:
            init_obj = torch.load(init_path, map_location=device, weights_only=True)
        except Exception as exc:  # noqa: BLE001 - report the unreadable file
            raise SystemExit(f"cannot read init weights {init_path}: {exc}") from exc
        state_dict: Any = init_obj
        if isinstance(init_obj, dict) and isinstance(init_obj.get("model"), dict):
            state_dict = init_obj["model"]
        elif isinstance(init_obj, dict) and isinstance(init_obj.get("state_dict"), dict):
            state_dict = init_obj["state_dict"]
        if not isinstance(state_dict, dict):
            raise SystemExit("init weights must be a state_dict or a checkpoint with a state_dict")
        try:
            model.load_state_dict(state_dict, strict=True)
        except RuntimeError as exc:
            raise SystemExit(f"init weights do not match the model architecture: {exc}") from exc
        _log(
            f"initialized from pretrained weights: {init_path} "
            f"license={init_license} sha256={init_sha256}"
        )

    head = ArcFace(len(train_identities), args.embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    last_path = checkpoint_dir / "last.pt"
    best_path = checkpoint_dir / "best.pt"
    state: dict[str, Any] | None = None
    if args.resume and last_path.exists():
        loaded = torch.load(  # nosec B614 - checkpoint written by this script
            last_path, map_location=device, weights_only=False
        )
        if not isinstance(loaded, dict):
            raise SystemExit(f"invalid checkpoint {last_path}: expected a dict")
        state = loaded
    try:
        plan = plan_resume(state, epochs=args.epochs)
    except ValueError as exc:
        raise SystemExit(f"invalid checkpoint {last_path}: {exc}") from exc
    if state is not None:
        for key in ("model", "head", "optimizer", "scheduler"):
            if key not in state:
                raise SystemExit(f"invalid checkpoint {last_path}: missing {key}")
        model.load_state_dict(state["model"])
        head.load_state_dict(state["head"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        if "numpy_rng" in state:
            np.random.set_state(state["numpy_rng"])
        if device.type == "cuda" and "cuda_rng" in state:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if plan.legacy_checkpoint:
            _log("legacy checkpoint has no batch position; resuming at the next epoch")
        _log(
            f"resumed from {last_path}: epoch={plan.start_epoch} "
            f"skip_batches={plan.skip_batches} step={plan.global_step} "
            f"best={plan.best_fnmr} stale={plan.stale_epochs}"
        )
    else:
        _log("starting fresh training")

    start_epoch = plan.start_epoch
    global_step = plan.global_step
    best_fnmr = plan.best_fnmr
    stale_epochs = plan.stale_epochs
    try:
        total_batches = batches_per_epoch(len(train_entries), args.batch_size)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if plan.skip_batches > total_batches:
        raise SystemExit(
            f"checkpoint batch_in_epoch={plan.skip_batches} exceeds "
            f"{total_batches} batches per epoch"
        )

    dataset = AlignedDataset(train_entries, label_map, augment=True, seed=seed)
    log_path = out_dir / "train_log.jsonl"

    def log_event(event: dict[str, Any]) -> None:
        event["elapsed_s"] = round(time.time() - started, 2)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    def save_checkpoint(
        *,
        epoch: int,
        batch_in_epoch: int,
        completed: bool,
        loss_sum: float,
        loss_count: int,
        name: str = "last.pt",
    ) -> None:
        payload: dict[str, Any] = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "model": model.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "epoch_completed": completed,
            "batch_in_epoch": batch_in_epoch,
            "global_step": global_step,
            "best_fnmr": best_fnmr,
            "stale_epochs": stale_epochs,
            "epoch_loss_sum": loss_sum,
            "epoch_loss_count": loss_count,
            "torch_rng": torch.get_rng_state(),
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "args": vars(args),
            "arch": "idem-mobilefacenet-v1",
            "embed_dim": args.embed_dim,
            "init_mode": init_mode,
            "init_weights": None if init_path is None else str(init_path),
            "init_weights_sha256": init_sha256,
            "init_weights_license": init_license,
        }
        if device.type == "cuda" and torch.cuda.is_available():
            payload["cuda_rng"] = torch.cuda.get_rng_state_all()
        _atomic_torch_save(payload, checkpoint_dir / name)

    last_completed_epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
        model.train()
        head.train()
        dataset.set_epoch(epoch)
        order = epoch_order(len(train_entries), seed=seed, epoch=epoch)
        skip_batches = plan.skip_batches if epoch == start_epoch else 0
        start_index = skip_batches * args.batch_size
        loader = DataLoader(
            Subset(dataset, order[start_index:]),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            drop_last=True,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        loss_sum = plan.epoch_loss_sum if epoch == start_epoch else 0.0
        loss_count = plan.epoch_loss_count if epoch == start_epoch else 0
        batches_done = skip_batches
        try:
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                embeddings = model(images)
                loss = head(embeddings, labels)
                loss.backward()
                optimizer.step()
                global_step += 1
                batches_done += 1
                loss_sum += float(loss.item())
                loss_count += 1
                if global_step % args.save_every_steps == 0:
                    save_checkpoint(
                        epoch=epoch,
                        batch_in_epoch=batches_done,
                        completed=False,
                        loss_sum=loss_sum,
                        loss_count=loss_count,
                    )
                if args.max_hours > 0 and (time.time() - started) >= args.max_hours * 3600.0:
                    save_checkpoint(
                        epoch=epoch,
                        batch_in_epoch=batches_done,
                        completed=False,
                        loss_sum=loss_sum,
                        loss_count=loss_count,
                    )
                    log_event(
                        {
                            "event": "time_budget_reached",
                            "epoch": epoch,
                            "batch_in_epoch": batches_done,
                            "step": global_step,
                            "loss": loss_sum / max(loss_count, 1),
                        }
                    )
                    _log("time budget reached; checkpoint saved for resume")
                    return 0
        except KeyboardInterrupt:
            save_checkpoint(
                epoch=epoch,
                batch_in_epoch=batches_done,
                completed=False,
                loss_sum=loss_sum,
                loss_count=loss_count,
            )
            log_event(
                {
                    "event": "interrupted",
                    "epoch": epoch,
                    "batch_in_epoch": batches_done,
                    "step": global_step,
                }
            )
            _log("interrupted; checkpoint saved for resume")
            return 130
        if batches_done != total_batches:
            raise SystemExit(
                f"epoch {epoch} ran {batches_done}/{total_batches} batches; "
                "refusing to mark it complete"
            )
        scheduler.step()
        train_loss = loss_sum / max(loss_count, 1)
        validation = _validate(
            model,
            val_entries,
            device,
            seed=seed,
            n_pairs=args.val_pairs,
            target_fmr=args.target_fmr,
        )
        fnmr = float(validation["fnmr_at_fmr_1e-3"])
        decision = update_early_stopping(
            best_fnmr=best_fnmr,
            stale_epochs=stale_epochs,
            metric=fnmr,
            patience=args.patience,
        )
        best_fnmr = decision.best_fnmr
        stale_epochs = decision.stale_epochs
        log_event(
            {
                "event": "epoch_end",
                "epoch": epoch,
                "step": global_step,
                "train_loss": round(train_loss, 6),
                "val": validation,
                "improved": decision.improved,
                "stale_epochs": stale_epochs,
            }
        )
        _log(
            f"epoch {epoch}: loss={train_loss:.4f} val_fnmr@1e-3={fnmr:.4f} "
            f"threshold={validation['threshold']:.4f} stale={stale_epochs}"
        )
        if decision.improved:
            save_checkpoint(
                epoch=epoch,
                batch_in_epoch=batches_done,
                completed=True,
                loss_sum=loss_sum,
                loss_count=loss_count,
                name="best.pt",
            )
        save_checkpoint(
            epoch=epoch,
            batch_in_epoch=batches_done,
            completed=True,
            loss_sum=loss_sum,
            loss_count=loss_count,
        )
        last_completed_epoch = epoch
        if decision.should_stop:
            _log(f"early stop after {stale_epochs} epochs without improvement")
            break

    # Export the best model (fallback to last) as ONNX and embeddings.
    export_state = torch.load(  # nosec B614 - checkpoint written by this script
        best_path if best_path.exists() else last_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(export_state["model"])
    model = model.to("cpu").eval()
    onnx_path = out_dir / "model.onnx"
    parity = _export_onnx(model, onnx_path)
    embeddings = _save_embeddings(model.to(device), manifest, device, out_dir)
    if init_mode == "scratch":
        mode_note = (
            "Model trained from random initial weights (scratch training, not a fine-tune). "
        )
    else:
        mode_note = (
            "Model initialized from licence-screened pretrained weights "
            f"(sha256 {init_sha256}, license {init_license}); ArcFace head trained from scratch. "
        )
    summary = {
        "arch": "MobileFaceNet-style (idem-mobilefacenet-v1) + ArcFace",
        "embed_dim": args.embed_dim,
        "seed": seed,
        "epochs_completed": max(last_completed_epoch + 1, 0),
        "best_val_fnmr_at_fmr_1e-3": (None if math.isinf(best_fnmr) else round(best_fnmr, 6)),
        "init_mode": init_mode,
        "init_weights": None if init_path is None else str(init_path),
        "init_weights_sha256": init_sha256,
        "init_weights_license": init_license,
        "resumed": state is not None,
        "onnx": parity,
        "embeddings": embeddings,
        "checkpoints": {"last": str(last_path), "best": str(best_path)},
        "note": (
            mode_note + "Validation-selected early stop; test split only for final embeddings. "
            "Next: run scripts/run_eval.py or scripts/run_face_eval.py with the exported "
            "embeddings/ONNX on the frozen test split, record ADR/model card, then INT8."
        ),
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    _log(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--identities", required=True)
    parser.add_argument("--cache-dir", default="data/finetune/aligned")
    parser.add_argument("--checkpoint-dir", default="data/finetune/checkpoints")
    parser.add_argument("--out-dir", default="data/finetune/out")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embed-dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--val-pairs", type=int, default=2000)
    parser.add_argument("--target-fmr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--max-identities", type=int, default=0)
    parser.add_argument("--max-hours", type=float, default=0.0, help="0 = no session limit")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--init-weights",
        default=None,
        help=(
            "optional licence-screened pretrained state_dict/checkpoint (.pt) "
            "under data/ or artifacts/"
        ),
    )
    parser.add_argument(
        "--init-weights-license",
        default=None,
        help="licence identifier recorded for --init-weights (required with --init-weights)",
    )
    args = parser.parse_args(argv)
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
