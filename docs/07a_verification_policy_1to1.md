# 07a — Verification Policy (1:1 Hostel Path)

**Scope:** 1:1 verification for the hostel access path only (`12_hostel_biometric_design.md`). One fresh observation is compared with **one** resident record that the resident selected. This is not 1:N re-identification; see `07_decision_policy.md`.
**Traceability:** BP §08. Decisions D-11 (float tolerance), D-12 (this policy), D-05 (targets TBD).
**Status:** design only; not approved for live use. Thresholds are NOT calibrated yet. No numbers below are performance claims.

## 1. Outcomes

| Outcome | Meaning | Access handling |
|---|---|---|
| `verified` | Score clears the threshold | Normal access through the door system (still subject to `12_hostel_biometric_design.md`) |
| `not_verified` | Score is below the threshold | Staff-confirmed denial by default; retry and non-biometric fallback offered |
| `uncertain` | Score is invalid, the sample is low quality, or policy cannot decide | Never grants access; retry or staff fallback. Fail closed |
| `insufficient_quality` | Quality gate rejected the sample | Retry or non-biometric fallback. No matching |

An outcome is never a disciplinary or high-impact decision from a face match alone (BP §08; `12_hostel_biometric_design.md`).

## 2. Inputs

| Input | Source | Notes |
|---|---|---|
| `quality.state` | Observation | Quality gate first: `insufficient` stops verification |
| `similarity` | Matcher, comparing the observation with the selected resident record | Must be finite and in `[-1, 1]`. **Not a probability** |
| `threshold` | Hostel calibration config | Calibrated on **impostor FMR** on hostel-domain consented data (no default value claimed) |
| `calibration_id` | Config | Required for reproducibility |

**Threshold only, no margin:** the resident's record is selected first (how — card or ID — is **TO CONFIRM**), so there is exactly one candidate template set to compare against. There is no second-best candidate to rank against. The threshold is set from the impostor distribution: the share of impostor checks (probe against a non-matching resident) that score at or above the threshold is the FMR. The hostel FMR target is much stricter than the Re-ID path and is **TBD after baseline** (D-05).

**Low quality is not verified:** a `low_quality` (not `insufficient`) sample never yields `verified`. It is downgraded to `uncertain` and routed to retry or the non-biometric fallback (D-12). This is the 1:1 hostel policy only; the 1:N policy keeps `match` with a `quality_warning` (A-07).

**Status:** this 1:1 policy is documentation only. It is NOT implemented in Phase 3.

## 3. Rules (evaluated in order)

EPS = 1e-9 (D-11). Before any per-person rule runs, config is loaded. A missing or invalid config (`threshold` absent/non-finite/outside `[-1, 1]`, or `calibration_id` missing) **raises `ConfigError` at load time** with reason `config_missing` or `config_invalid` (D-11). It never appears as a per-person outcome.

| Step | Condition | Outcome | Reason code |
|---|---|---|---|
| V-1 | `quality.state == "insufficient"` | `insufficient_quality` | `low_quality_input` |
| V-2 | `quality.state == "low_quality"` (regardless of score) | `uncertain`; routed to retry or non-biometric fallback (D-12) | `low_quality_sample` |
| V-3 | Similarity is not finite or is outside `[-1, 1]` | `uncertain` (fail closed) | `invalid_score` |
| V-4 | Similarity ≥ `threshold − EPS` | `verified` | `above_threshold` |
| V-5 | Similarity < `threshold − EPS` | `not_verified` | `below_threshold` |

Rule order: quality gate first (V-1), then low-quality downgrade (V-2) before any score can verify, then score validation (V-3), then threshold comparison (V-4/V-5). Cross-observation anomalies never change this outcome.

**Never:** verify without a calibrated threshold and `calibration_id`. Never treat similarity as a probability. Never auto-grant on invalid score. Never make denial automatic by default: denial is **staff-confirmed** (G-07).

## 4. Output shape (planned)

| Field | Description |
|---|---|
| `observation_id` | Links to observation |
| `resident_record_ref` | Reference to the selected resident record (not the template) |
| `outcome` | One of the four values above |
| `reason_code` | Machine-readable rule code |
| `similarity` | Score used (null where not applicable) |
| `threshold_used`, `calibration_id` | Reproducibility |
| `model_version`, `quality_state` | Propagated from observation |
| `quality_warning` | not used by the 1:1 policy: a low-quality sample is always `uncertain` (D-12) |
| `staff_confirmation_required` | true for `not_verified` and `uncertain` (staff-confirmed denial by default) |
| `fallback_offered` | true when retry or non-biometric fallback is offered |

## 5. Calibration procedure (hostel-specific)

1. Use consented hostel-domain validation data only; never CelebA and never the Re-ID dev gallery (DS-05, D-04).
2. Build genuine checks (resident probe vs own record) and **impostor checks** (probe vs non-matching resident records).
3. Pick `threshold` from the impostor FMR curve for the approved hostel target once it exists; before targets exist, record the curve only (D-05).
4. Record `calibration_id`, dataset hashes, model_version, selected value, and date.
5. Re-calibrate whenever the model, normalizer, quality gate or enrollment process changes.
6. Stub runs (`stub-*` model versions) never calibrate; their reports say **"not evidence"** (D-08).

## 6. Test-case table (for Phase 3 unit tests)

All tests use synthetic scores and a synthetic threshold; they verify rules, not accuracy. EPS = 1e-9, D-11.

| ID | Quality | Similarity | Threshold | Expected outcome | Reason code |
|---|---|---|---|---|---|
| VT-01 | usable | 0.90 | 0.80 | `verified` | above_threshold |
| VT-02 | usable | 0.80 (equal to threshold) | 0.80 | `verified` (boundary passes with EPS) | above_threshold |
| VT-03 | usable | 0.799999 (just under threshold) | 0.80 | `not_verified` | below_threshold |
| VT-04 | insufficient | 0.99 | 0.80 | `insufficient_quality` (quality gate first; score ignored) | low_quality_input |
| VT-05 | n/a (config test) | 0.90 | missing | raises `ConfigError` at config load; no decision result | config_missing |
| VT-06 | usable | NaN | 0.80 | `uncertain` (fail closed) | invalid_score |
| VT-07 | usable | 1.5 (outside `[-1, 1]`) | 0.80 | `uncertain` (fail closed) | invalid_score |
| VT-08 | low_quality | 0.90 | 0.80 | `uncertain` (downgraded; routed to retry/fallback; D-12) | low_quality_sample |
| VT-09 | usable | 0.50 | 0.80 | `not_verified` (staff confirms denial) | below_threshold |
| VT-10 | n/a (config test) | 0.90 | NaN | raises `ConfigError` at config load; no decision result | config_invalid |

## 7. Open items

| Item | Status |
|---|---|
| How the resident selects their record (card, ID, or other) | TO CONFIRM |
| Hostel threshold value and FMR target + approver | TBD after baseline (D-05) |
| Low-quality (not insufficient) sample | Decided (D-12): downgraded to `uncertain`, routed to retry or non-biometric fallback; never `verified` |
| Config errors at load time | Decided (D-11): missing or invalid config raises `ConfigError` (`config_missing` / `config_invalid`), never a per-person outcome |
| Staff-confirmed denial workflow and fallback | TO CONFIRM; default staff-confirmed (G-07) |
| Whether access denial is automated or staff-confirmed | TO CONFIRM; default staff-confirmed |
