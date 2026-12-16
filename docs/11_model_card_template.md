# 11 — Model Card Template

One card per model (detector, embedder, quality gate, normalizer). Fill after selection; before selection use with `model_version = "stub-0.0.0"` and mark **"not evidence"**. Traceability: BP §06, §07, §10; D-03, D-08.

```
# Model Card: <component> — <model name> — <version>

## Identity
- Component: detector | embedder | quality gate | normalizer
- Model name and version:
- model_version string used in observations:
- Selected by ADR: ADR-00X
- Date:

## Source and license
- Upstream source / repository:
- License name and version:
- Weight terms / redistribution terms:
- License screen verdict + reviewer:
- Training data (as stated by authors):
- Are we redistributing weights? How?

## Inputs and outputs
- Input: image/crop size, channels, color space, preprocessing
- Output: boxes | quality scores | embedding dimension and dtype
- Preprocessing constraints / alignment used:
- Runtime: ONNX Runtime / PyTorch version; CPU/GPU; quantization

## Intended use
- Path: A multi-camera | B multi-drone | C hostel (verification only)
- Role in pipeline:
- Data domains validated on:

## Evaluation summary (measured only)
| Metric | Value | Dataset/split | Machine | Run ID |
|---|---|---|---|---|
- Calibration ID / threshold used:

## Limitations and known failure modes
- Domain gaps (CelebA → consented → pilot → operational):
- Quality conditions where it fails (lighting, pose, blur, distance, occlusion):
- Demographic performance notes (only if measured):
- Fairness/safety caveats:

## Ethical / legal notes
- Consent/license constraints on use:
- Restrictions on operational use:
- Privacy notes (template storage, retention):

## Version history
| Version | Date | Change | Re-evaluated? |
|---|---|---|---|

## Open items
- TO CONFIRM:
```

## Rules

- No unmeasured metric appears in a card.
- Stub cards say: "Placeholder stub. No accuracy, speed or fitness claim. Reports using this model are not evidence."
- Update the card when version, license or calibration changes.
- A card is required for every model before milestone exit (BP §10).
