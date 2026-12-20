# ruff: noqa: E501
"""Render futuristic README visuals from the recorded Stage-1 run.

Reads only committed result JSON files under eval/results/ and writes PNGs to
docs/assets/readme/. No accuracy numbers are invented here: every value comes
from eval/results/celeba-subset2000-v1/metrics.json, bench.json or the
synthetic scenario metrics. The hero banner is illustrative artwork, not data.

Run: python scripts/make_readme_assets.py   (this module is called from there)
"""

from __future__ import annotations

import math

from make_readme_assets import (
    AMBER,
    BORDER,
    CARD,
    CARD_2,
    CYAN,
    GREEN,
    MUTED,
    OUT,
    PINK,
    RED,
    SLATE,
    TEXT,
    VIOLET,
    Canvas,
    S,
    header,
    load,
)
from PIL import Image, ImageDraw

LIME = (163, 230, 53)
ORANGE = (251, 146, 60)
TEAL = (45, 212, 191)
BLUE = (96, 165, 250)
INDIGO = (129, 140, 248)
ROSE = (251, 113, 133)
DARK_CARD = (10, 17, 35)
DARKER = (7, 12, 26)


def glow(
    c: Canvas,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[int, int, int],
    alpha: int = 72,
) -> None:
    overlay = Image.new("RGBA", c.im.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    for factor, a in ((1.0, alpha // 5), (0.68, alpha // 3), (0.4, alpha // 2), (0.22, alpha)):
        od.ellipse(
            [
                (cx - rx * factor) * S,
                (cy - ry * factor) * S,
                (cx + rx * factor) * S,
                (cy + ry * factor) * S,
            ],
            fill=(*color, a),
        )
    c.im = Image.alpha_composite(c.im.convert("RGBA"), overlay).convert("RGB")
    c.d = ImageDraw.Draw(c.im)


def arc(
    c: Canvas,
    cx: float,
    cy: float,
    r: float,
    start: float,
    end: float,
    color: tuple[int, int, int],
    width: float,
) -> None:
    c.d.arc(
        [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
        start=start,
        end=end,
        fill=color,
        width=max(1, int(width * S)),
    )


def dot(c: Canvas, x: float, y: float, r: float, color: tuple[int, int, int]) -> None:
    c.d.ellipse(
        [(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S],
        fill=color,
    )


def bezier(
    p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], n: int = 28
) -> list[tuple[float, float]]:
    points = []
    for i in range(n + 1):
        t = i / n
        x = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0]
        y = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]
        points.append((x, y))
    return points


def metric_pill(c: Canvas, x: float, y: float, label: str, color: tuple[int, int, int]) -> float:
    return c.pill(x, y, label, color, size=11.5, pad_x=10, height=27)


def pct(value: float, digits: int = 2) -> str:
    return f"{100.0 * value:.{digits}f}%"


def make_hero_futuristic() -> None:
    c = Canvas(1800, 760)
    glow(c, 360, 170, 520, 300, CYAN, 70)
    glow(c, 1460, 150, 520, 300, PINK, 62)
    glow(c, 900, 660, 700, 280, VIOLET, 58)
    glow(c, 240, 620, 380, 240, AMBER, 38)
    glow(c, 1580, 600, 380, 240, TEAL, 42)

    # HUD rings around the central mesh face.
    for r, col, w in ((258, CYAN, 2.2), (286, VIOLET, 1.4), (330, PINK, 1.2), (366, TEAL, 1.0)):
        arc(c, 900, 405, r, -150, 150, col, w)
        arc(c, 900, 405, r, 30, 210, col, w)
    for deg in range(0, 360, 30):
        a = math.radians(deg)
        x0, y0 = 900 + 270 * math.cos(a), 405 + 270 * math.sin(a)
        x1, y1 = 900 + 286 * math.cos(a), 405 + 286 * math.sin(a)
        c.line([(x0, y0), (x1, y1)], color=CYAN if deg % 60 == 0 else SLATE, width=1.2)

    # Abstract wireframe head mesh.
    pts = [
        (900, 232),
        (818, 262),
        (772, 332),
        (770, 418),
        (806, 502),
        (900, 566),
        (994, 502),
        (1030, 418),
        (1028, 332),
        (982, 262),
    ]
    mesh_edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 0)]
    for a, b in mesh_edges:
        c.line([pts[a], pts[b]], color=CYAN, width=2.0)
    inner = {
        "eye_l": (840, 380),
        "eye_r": (960, 380),
        "nose": (900, 440),
        "mouth_l": (856, 482),
        "mouth_r": (944, 482),
        "forehead": (900, 300),
        "chin": (900, 545),
        "cheek_l": (806, 440),
        "cheek_r": (994, 440),
    }
    mesh_edges_inner = [
        ("forehead", "eye_l"),
        ("forehead", "eye_r"),
        ("eye_l", "eye_r"),
        ("eye_l", "nose"),
        ("eye_r", "nose"),
        ("nose", "mouth_l"),
        ("nose", "mouth_r"),
        ("mouth_l", "mouth_r"),
        ("eye_l", "cheek_l"),
        ("eye_r", "cheek_r"),
        ("cheek_l", "nose"),
        ("cheek_r", "nose"),
        ("mouth_l", "chin"),
        ("mouth_r", "chin"),
        ("cheek_l", "mouth_l"),
        ("cheek_r", "mouth_r"),
    ]
    for name_a, name_b in mesh_edges_inner:
        c.line(
            [inner[name_a], inner[name_b]],
            color=VIOLET if "cheek" in name_a + name_b else PINK,
            width=1.3,
        )
    for x, y in pts:
        dot(c, x, y, 4.0, CYAN)
    for x, y in inner.values():
        dot(c, x, y, 3.4, PINK if (x, y) != inner["nose"] else AMBER)

    # Eyes, nose and mouth accents.
    c.line([(824, 380), (856, 380)], color=PINK, width=3)
    c.line([(944, 380), (976, 380)], color=PINK, width=3)
    arc(c, 900, 470, 34, 25, 155, AMBER, 2.4)
    c.line([(900, 420), (890, 448), (904, 448)], color=TEAL, width=2.2)

    # Six camera nodes with light trails into the mesh.
    nodes = [
        ("CAM-01", 150, 250, CYAN, "entrance"),
        ("CAM-02", 104, 400, VIOLET, "corridor"),
        ("CAM-03", 150, 550, PINK, "hall"),
        ("CAM-04", 1650, 250, GREEN, "exit"),
        ("CAM-05", 1696, 400, AMBER, "doorway"),
        ("CAM-06", 1650, 550, TEAL, "drone"),
    ]
    for label, nx, ny, col, zone in nodes:
        target = (900, 405)
        trail = bezier(
            (nx + (60 if nx < 900 else -60), ny), (nx + (340 if nx < 900 else -340), ny), target
        )
        c.line(trail, color=col, width=1.6)
        dot(c, trail[len(trail) // 2][0], trail[len(trail) // 2][1], 3.2, col)
        x = nx - 64
        y = ny - 32
        c.rect(x, y, 128, 64, fill=DARKER, outline=col, width=1.8, radius=14)
        c.rect(x + 14, y + 18, 30, 24, fill=CARD_2, outline=col, width=1.4, radius=6)
        dot(c, x + 29, y + 30, 5.5, col)
        c.text(x + 56, y + 20, label, 12.5, TEXT, bold=True, anchor="la")
        c.text(x + 56, y + 40, zone, 10.5, MUTED, mono=True, anchor="la")

    # Title block.
    c.rect(84, 42, 6, 96, fill=CYAN, outline=CYAN, radius=3)
    c.text(112, 34, "I D E M", 58, TEXT, bold=True, anchor="la")
    c.text(
        114,
        104,
        "MULTI-VIEW FACE RE-IDENTIFICATION // CPU-FIRST // AUDIT-READY",
        15,
        CYAN,
        bold=True,
        anchor="la",
    )
    metric_pill(c, 1320, 42, "PROTOTYPE v0.1.0", AMBER)
    metric_pill(c, 1520, 42, "ILLUSTRATIVE ART", SLATE)
    c.text(
        900,
        705,
        "SIX VIEWS  ·  ONE IDENTITY GRAPH  ·  ZERO FORCED GUESSES",
        18,
        TEXT,
        bold=True,
        anchor="mm",
    )
    c.text(
        1740,
        730,
        "artwork not evidence · actual metrics in next panels",
        10.5,
        MUTED,
        mono=True,
        anchor="ra",
    )
    c.save("hero_futuristic.png")


def make_mission_control() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    rc = m["verification"]["roc"]["quality_passing"]["fnmr_at_fmr"]
    qp = m["verification"]["targets"]["1e-3"]["quality_passing"]
    op = m["open_set"]
    res = m["resources"]
    lat = m["latency"]["total_ms"]
    c = Canvas(1800, 1060)
    glow(c, 380, 370, 520, 360, RED, 42)
    glow(c, 1480, 240, 480, 300, CYAN, 40)
    header(
        c,
        "IDEM // STAGE-1 MISSION CONTROL",
        "Actual run subset2000-v1 · CelebA aligned subset · 2,000 identities · 39,632 images · seed 0",
        accent=RED,
    )

    # Primary gate card.
    c.rect(70, 150, 760, 430, fill=DARK_CARD, outline=RED, width=2.0, radius=20)
    c.rect(70, 150, 760, 8, fill=RED, outline=RED, radius=4)
    c.text(108, 186, "PRIMARY GATE // MISSED", 17, RED, bold=True, anchor="la")
    c.text(108, 236, f"{pct(rc['1e-3'])}", 108, TEXT, bold=True, anchor="la")
    c.text(108, 362, "FNMR @ FMR = 1e-3", 22, TEXT, bold=True, anchor="la")
    c.text(
        108, 398, "Target ≤ 5% · ROC threshold · quality-passing test pairs", 14, MUTED, anchor="la"
    )
    c.text(
        108,
        428,
        "95% CI [11.30%, 16.38%] · 5,983 genuine / 5,980 impostor pairs",
        14,
        MUTED,
        anchor="la",
    )
    c.rect(108, 468, 684, 78, fill=(32, 16, 27), outline=(120, 45, 62), radius=12)
    c.text(
        128,
        486,
        f"FNMR @ 1e-2  {pct(rc['1e-2'])}     ·     FNMR @ 1e-4  {pct(rc['1e-4'])}",
        14,
        TEXT,
        bold=True,
        anchor="la",
    )
    c.text(
        128,
        514,
        f"Frozen val threshold {m['calibration']['threshold']:.6f} → test FMR {pct(qp['fmr'], 3)} · FNMR {pct(qp['fnmr'])}",
        12.5,
        MUTED,
        mono=True,
        anchor="la",
    )
    metric_pill(c, 650, 176, "NOT DEPLOYED", RED)

    # Four passing cards.
    cards = [
        (
            "OPEN-SET RANK-1",
            f"{pct(op['rank']['rank_1'])}",
            "PASS",
            LIME,
            f"target ≥ 90% · rank-5 {pct(op['rank']['rank_5'])} · {op['known_probes']:,} known probes",
        ),
        (
            "LATENCY p95",
            f"{lat['p95']:.2f} ms",
            "PASS",
            CYAN,
            f"p50 {lat['p50']:.2f} ms · target ≤ 80 ms · {lat['n']} faces, 2 ORT threads",
        ),
        (
            "MODEL FOOTPRINT",
            f"{res['model_size_mb']:.2f} MB",
            "PASS",
            VIOLET,
            "target ≤ 40 MB · FP32 ONNX · YuNet 0.233 + SFace 38.696",
        ),
        (
            "THROUGHPUT EST.",
            f"{res['capacity_faces_per_s_single_process_estimate']:.2f} f/s",
            "PASS",
            AMBER,
            "target ≥ 24 faces/s · single-process estimate, excludes I/O",
        ),
    ]
    for i, (label, value, status, col, sub) in enumerate(cards):
        x = 870 + (i % 2) * 430
        y = 150 + (i // 2) * 215
        c.rect(x, y, 410, 195, fill=CARD, outline=col, width=1.5, radius=18)
        c.rect(x, y, 410, 5, fill=col, outline=col, radius=3)
        c.text(x + 28, y + 24, label, 14, MUTED, bold=True, anchor="la")
        c.text(x + 28, y + 52, value, 43, col, bold=True, anchor="la")
        c.pill(x + 292, y + 22, status, col, size=12, pad_x=11, height=28)
        c.text(x + 28, y + 128, sub, 12.5, TEXT, anchor="la")
        if label == "OPEN-SET RANK-1":
            c.text(
                x + 28,
                y + 154,
                f"⚠ unknown FAR {pct(op['unknown_false_accept_rate_at_threshold'])} ({op['unknown_false_accept_count']}/{op['unknown_probes']})",
                12.5,
                AMBER,
                bold=True,
                anchor="la",
            )

    # Data strip.
    strip = [
        ("IDENTITIES", "2,000", "of 10,177 · seed 99"),
        ("IMAGES", "39,632", "aligned CelebA stills"),
        ("TEST IMAGES", "6,567", "339 test identities"),
        ("TEST PAIRS", "12,000", "6,000 genuine + 6,000 impostor"),
        ("OPEN-SET", "271 / 4,985 / 638", "gallery / known / unknown"),
        ("DETECTION", "99.95%", "0.048% failure · 0.16% quality reject"),
    ]
    for i, (label, value, sub) in enumerate(strip):
        x = 70 + i * 278
        c.rect(x, 610, 263, 130, fill=CARD, outline=BORDER, radius=14)
        c.text(x + 18, 630, label, 11.5, MUTED, bold=True, anchor="la")
        c.text(
            x + 18,
            660,
            value,
            24 if len(value) < 13 else 19,
            [CYAN, LIME, VIOLET, PINK, AMBER, TEAL][i],
            bold=True,
            anchor="la",
        )
        c.text(x + 18, 702, sub, 10.8, MUTED if i != 5 else TEXT, anchor="la")

    # Warning and verification cards.
    c.rect(70, 770, 820, 190, fill=(30, 23, 12), outline=AMBER, width=1.8, radius=18)
    c.text(100, 798, "⚠ OPEN-SET WARNING", 16, AMBER, bold=True, anchor="la")
    c.text(
        100,
        830,
        f"{pct(op['unknown_false_accept_rate_at_threshold'])}",
        48,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.text(
        330,
        846,
        f"unknown-probe FAR at frozen threshold\n({op['unknown_false_accept_count']} of {op['unknown_probes']} unknown probes)",
        14,
        TEXT,
        anchor="la",
    )
    c.text(
        100,
        912,
        "With the 1:N margin policy: 25/1,305 unknown probes matched (1.92%); 22.91% uncertain. Review before candidate search.",
        12.2,
        MUTED,
        anchor="la",
    )

    c.rect(920, 770, 810, 190, fill=CARD, outline=TEAL, width=1.8, radius=18)
    c.text(950, 798, "✓ VERIFIED CHECKS", 16, TEAL, bold=True, anchor="la")
    checks = [
        ("Sanity checks", "7 pass · 0 fail · 1 skipped (LFW)", LIME),
        ("Parity vs OpenCV", "cosine 0.9999991", CYAN),
        ("Embedding determinism", "max |diff| 0.0", VIOLET),
        ("Split / pair determinism", "hashes match · leakage 0", GREEN),
        ("Real-face re-embed", "10/10 matched, max diff 0.0", GREEN),
        ("Model SHA256", "YuNet + SFace verified", AMBER),
    ]
    for i, (k, v, col) in enumerate(checks):
        x = 950 + (i % 2) * 392
        y = 832 + (i // 2) * 36
        dot(c, x + 4, y + 8, 4.5, col)
        c.text(x + 18, y, k, 12.2, TEXT, bold=True, anchor="la")
        c.text(x + 18, y + 17, v, 11.2, MUTED, mono=True, anchor="la")
    c.text(
        70,
        1004,
        "Source: eval/results/celeba-subset2000-v1/REPORT.md · measured development benchmark on aligned celebrity stills; possibly optimistic; not a deployment claim.",
        12,
        MUTED,
        anchor="la",
    )
    c.save("mission_control.png")


def make_verification_dashboard() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    roc = m["verification"]["roc"]["quality_passing"]["fnmr_at_fmr"]
    qp = m["verification"]["targets"]["1e-3"]["quality_passing"]
    ap = m["verification"]["targets"]["1e-3"]["all_pairs"]
    c = Canvas(1800, 1040)
    glow(c, 420, 420, 560, 360, PINK, 30)
    glow(c, 1450, 320, 420, 320, CYAN, 30)
    header(
        c,
        "VERIFICATION // REALITY CHECK",
        "Held-out test pairs · thresholds fitted on validation only · one test opening",
        accent=PINK,
    )
    # Bar chart card.
    c.rect(70, 150, 900, 600, fill=DARK_CARD, outline=BORDER, radius=18)
    c.text(104, 178, "FNMR AT TARGET FMR (quality-passing, ROC)", 15, TEXT, bold=True, anchor="la")
    c.text(104, 204, "Lower is better · target ≤ 5% at 1e-3", 12.5, MUTED, anchor="la")
    c.text(936, 178, "— — TARGET 5%", 13, RED, bold=True, anchor="ra")
    base_y, top_y, x0, bar_w, gap = 610, 250, 150, 150, 130
    max_val = 0.20
    for frac in (0.05, 0.10, 0.15, 0.20):
        y = base_y - (frac / max_val) * (base_y - top_y)
        c.dashed(x0 - 20, y, 920, y, (32, 47, 78), width=1.0)
        c.text(920, y - 8, f"{int(frac * 100)}%", 11, MUTED, mono=True, anchor="ra")
    target_y = base_y - (0.05 / max_val) * (base_y - top_y)
    c.dashed(x0 - 20, target_y, 920, target_y, RED, width=2.0, dash=9, gap=6)
    bars = [("1e-2", roc["1e-2"], CYAN), ("1e-3", roc["1e-3"], PINK), ("1e-4", roc["1e-4"], VIOLET)]
    for i, (label, value, col) in enumerate(bars):
        x = x0 + i * (bar_w + gap)
        h = (value / max_val) * (base_y - top_y)
        c.rect(x, base_y - h, bar_w, h, fill=col, outline=col, radius=10)
        c.text(x + bar_w / 2, base_y - h - 34, pct(value), 27, col, bold=True, anchor="mm")
        c.text(x + bar_w / 2, base_y + 18, f"FMR {label}", 14, TEXT, bold=True, anchor="mm")
        status = "MISS" if value > 0.05 else "PASS"
        c.pill(
            x + bar_w / 2 - 35,
            base_y + 38,
            status,
            RED if status == "MISS" else LIME,
            size=11,
            pad_x=12,
            height=24,
        )
    c.text(
        104,
        706,
        f"All-pairs view at 1e-3 (failures count as fail): {pct(ap['fnmr'])} FNMR · {pct(ap['fmr'])} FMR",
        12.5,
        MUTED,
        anchor="la",
    )

    # Frozen threshold card.
    c.rect(1010, 150, 720, 250, fill=CARD, outline=CYAN, width=1.6, radius=18)
    c.text(1040, 176, "FROZEN VALIDATION OPERATING POINT", 14, CYAN, bold=True, anchor="la")
    c.text(
        1040,
        204,
        f"threshold {m['calibration']['threshold']:.6f} · margin {m['calibration']['margin']}",
        20,
        TEXT,
        bold=True,
        mono=True,
        anchor="la",
    )
    c.rect(1040, 250, 320, 118, fill=DARKER, outline=BORDER, radius=12)
    c.text(1060, 266, "TEST FMR", 11.5, MUTED, bold=True, anchor="la")
    c.text(1060, 288, pct(qp["fmr"], 3), 30, CYAN, bold=True, anchor="la")
    c.text(1060, 328, "CI [0.050%, 0.234%]", 11.5, MUTED, mono=True, anchor="la")
    c.rect(1380, 250, 320, 118, fill=DARKER, outline=BORDER, radius=12)
    c.text(1400, 266, "TEST FNMR", 11.5, MUTED, bold=True, anchor="la")
    c.text(1400, 288, pct(qp["fnmr"]), 30, PINK, bold=True, anchor="la")
    c.text(1400, 328, "CI [10.448%, 15.619%]", 11.5, MUTED, mono=True, anchor="la")
    c.text(
        1040,
        380,
        "Validation pairs: 5,987 genuine / 5,986 impostor · Test: 5,983 / 5,980",
        11.8,
        MUTED,
        mono=True,
        anchor="la",
    )

    # Sanity checks card.
    c.rect(1010, 425, 720, 280, fill=CARD, outline=TEAL, width=1.6, radius=18)
    c.text(1040, 452, "SANITY CHECKS // SECTION 5", 14, TEAL, bold=True, anchor="la")
    checks = [
        ("Self-match", "PASS", "min cosine ≥ 0.999"),
        ("Pair / identity leakage", "PASS", "0 overlaps"),
        ("Split + pair determinism", "PASS", "hashes identical"),
        ("Embedding determinism", "PASS", "max diff 0.0"),
        ("OpenCV parity", "PASS", "cosine 0.9999991"),
        ("Shuffled labels", "PASS", "FNMR 0.996 / FMR 0.0035"),
        ("LFW sanity", "SKIPPED", "terms unclear / site down"),
    ]
    for i, (name, status, detail) in enumerate(checks):
        y = 486 + i * 28
        dot(c, 1048, y + 7, 4.5, LIME if status == "PASS" else AMBER)
        c.text(1064, y, name, 12.2, TEXT, anchor="la")
        c.text(1280, y, status, 12.0, LIME if status == "PASS" else AMBER, bold=True, anchor="la")
        c.text(1400, y, detail, 11.6, MUTED, mono=True, anchor="la")

    # Threshold table strip.
    c.rect(70, 775, 1660, 205, fill=DARK_CARD, outline=BORDER, radius=18)
    c.text(
        104,
        800,
        "VALIDATION-FITTED THRESHOLDS // TEST OPERATING POINTS",
        14,
        TEXT,
        bold=True,
        anchor="la",
    )
    cols = [
        ("TARGET FMR", "1e-2", "0.303074", "FNMR 9.57% all · 9.31% QP"),
        ("TARGET FMR", "1e-3", "0.371719", "FNMR 13.25% all · 13.00% QP"),
        ("TARGET FMR", "1e-4", "0.416023", "FNMR 16.35% all · 16.11% QP"),
    ]
    for i, (a, b, thr, detail) in enumerate(cols):
        x = 104 + i * 536
        c.rect(x, 832, 510, 118, fill=CARD, outline=BORDER, radius=14)
        c.text(x + 22, 848, f"{a} {b}", 13, CYAN, bold=True, anchor="la")
        c.text(x + 22, 874, thr, 32, TEXT, bold=True, mono=True, anchor="la")
        c.text(x + 22, 918, detail, 12.3, MUTED, anchor="la")
    c.text(
        70,
        1004,
        "The baseline misses the primary gate. Do not deploy it; the next remedy is a GPU fine-tune, currently BLOCKED_ON_USER.",
        12.5,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("verification_dashboard.png")


def make_decision_flow() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    d = m["decisions"]
    prop = d["outcome_proportions"]["proportions"]
    counts = d["outcome_proportions"]["counts"]
    total = d["outcome_proportions"]["total"]
    mp = d["match_precision"]
    ea = m["error_analysis"]
    c = Canvas(1800, 980)
    glow(c, 430, 460, 480, 380, GREEN, 30)
    glow(c, 1430, 430, 460, 350, PINK, 28)
    header(
        c,
        "DECISION FLOW // 1:N POLICY",
        "All non-gallery test images queried against the 80% test gallery · four honest outcomes",
        accent=GREEN,
    )
    # Donut.
    c.rect(70, 150, 720, 600, fill=DARK_CARD, outline=BORDER, radius=18)
    cx, cy, r_out, inner = 430, 475, 210, 130
    segments = [
        (prop["match"], GREEN),
        (prop["no_match"], PINK),
        (prop["uncertain"], AMBER),
        (prop["insufficient_quality"], VIOLET),
    ]
    arc(c, cx, cy, r_out, 0, 360, (24, 36, 62), r_out - inner)
    start = -90.0
    for frac, col in segments:
        end = start + frac * 360.0
        arc(c, cx, cy, r_out, start, max(start + 0.8, end - 0.7), col, r_out - inner)
        start = end
    c.text(cx, cy - 18, f"{total:,}", 50, TEXT, bold=True, anchor="mm")
    c.text(cx, cy + 26, "NON-GALLERY QUERIES", 11.5, MUTED, bold=True, anchor="mm")
    c.text(cx, cy + 48, "6,567 test images − 271 gallery", 10.5, MUTED, mono=True, anchor="mm")
    legends = [
        ("MATCH", prop["match"], counts["match"], GREEN),
        ("NO MATCH", prop["no_match"], counts["no_match"], PINK),
        ("UNCERTAIN", prop["uncertain"], counts["uncertain"], AMBER),
        (
            "INSUFFICIENT QUALITY",
            prop["insufficient_quality"],
            counts["insufficient_quality"],
            VIOLET,
        ),
    ]
    for i, (name, frac, count, col) in enumerate(legends):
        x = 104 + (i % 2) * 340
        y = 668 + (i // 2) * 34
        dot(c, x, y + 8, 5, col)
        c.text(x + 16, y, f"{name}  {pct(frac)}  ({count:,})", 11.5, TEXT, bold=True, anchor="la")

    # KPI cards.
    kpis = [
        (
            "MATCH PRECISION",
            f"{pct(mp['precision'])}",
            f"{mp['correct_matches']:,} / {mp['matches']:,} matches correct",
            LIME,
        ),
        (
            "FALSE MATCHES",
            f"{ea['false_matches_total']}",
            "impostor pairs at/above threshold",
            PINK,
        ),
        (
            "FALSE NON-MATCHES",
            f"{ea['false_non_matches_total']}",
            "775 no quality flag · 3 low quality",
            AMBER,
        ),
        (
            "UNKNOWN-PROBE FAR",
            f"{pct(m['open_set']['unknown_false_accept_rate_at_threshold'])}",
            f"{m['open_set']['unknown_false_accept_count']}/{m['open_set']['unknown_probes']} at verification threshold",
            RED,
        ),
    ]
    for i, (label, value, sub, col) in enumerate(kpis):
        x = 830 + (i % 2) * 455
        y = 150 + (i // 2) * 205
        c.rect(x, y, 435, 185, fill=CARD, outline=col, width=1.5, radius=18)
        c.text(x + 28, y + 24, label, 12.5, MUTED, bold=True, anchor="la")
        c.text(x + 28, y + 50, value, 46, col, bold=True, anchor="la")
        c.text(x + 28, y + 132, sub, 12.0, TEXT, anchor="la")

    # Unknown probe policy + reason codes.
    c.rect(830, 565, 890, 185, fill=CARD, outline=BORDER, radius=18)
    up = d["unknown_probes"]
    c.text(860, 590, "UNKNOWN PROBES THROUGH THE 1:N POLICY", 13, AMBER, bold=True, anchor="la")
    c.text(
        860,
        620,
        f"{up['total']:,} unknown non-gallery queries",
        12.2,
        MUTED,
        mono=True,
        anchor="la",
    )
    bar_x, bar_y, bar_w = 860, 658, 830
    colors_map = {
        "match": RED,
        "uncertain": AMBER,
        "no_match": TEAL,
        "insufficient_quality": VIOLET,
    }
    cursor = bar_x
    for key in ("match", "uncertain", "no_match", "insufficient_quality"):
        w = bar_w * up["proportions"][key]
        c.rect(
            cursor, bar_y, max(w, 1.5), 26, fill=colors_map[key], outline=colors_map[key], radius=5
        )
        cursor += w
    lx = 860
    for key in ("match", "uncertain", "no_match", "insufficient_quality"):
        c.text(
            lx,
            700,
            f"{key.replace('_', ' ')} {pct(up['proportions'][key])} ({up['counts'][key]})",
            11.2,
            colors_map[key],
            bold=True,
            anchor="la",
        )
        lx += 210

    c.rect(70, 780, 1650, 150, fill=DARK_CARD, outline=BORDER, radius=18)
    c.text(104, 802, "REASON CODES // WHY THE POLICY CHOSE", 13.5, TEXT, bold=True, anchor="la")
    reasons = [
        (
            "clears_threshold_and_margin",
            d["reason_codes"].get("clears_threshold_and_margin", 0),
            GREEN,
        ),
        ("below_threshold", d["reason_codes"].get("below_threshold", 0), PINK),
        ("close_candidates", d["reason_codes"].get("close_candidates", 0), AMBER),
        ("low_quality_input", d["reason_codes"].get("low_quality_input", 0), VIOLET),
    ]
    max_count = max(v for _, v, _ in reasons)
    for i, (name, value, col) in enumerate(reasons):
        y = 838 + i * 21
        c.text(104, y, name, 11.5, MUTED, mono=True, anchor="la")
        w = 600 * (value / max_count)
        c.rect(360, y + 1, max(w, 2), 11, fill=col, outline=col, radius=4)
        c.text(980, y, f"{value:,}", 11.5, TEXT, bold=True, mono=True, anchor="la")
    c.text(
        70,
        950,
        "Unknown-probe FAR at the verification threshold is a warning, not a pass: review the threshold/margin before any candidate-search use.",
        12.2,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("decision_flow.png")


def _bar_row(
    c: Canvas,
    x: float,
    y: float,
    w: float,
    label: str,
    sub: str,
    value: float,
    max_value: float,
    color: tuple[int, int, int],
    right: str,
    pill: tuple[str, tuple[int, int, int]],
) -> None:
    c.text(x, y, label, 13.5, TEXT, bold=True, anchor="la")
    c.text(x, y + 20, sub, 10.8, MUTED, mono=True, anchor="la")
    c.rect(x, y + 41, w, 14, fill=(13, 24, 44), outline=BORDER, width=1.0, radius=7)
    bw = max(4, w * min(1.0, value / max_value))
    c.rect(x, y + 41, bw, 14, fill=color, outline=color, radius=7)
    c.text(x + w, y + 4, right, 16, color, bold=True, anchor="ra")
    c.pill(x + w - 82, y + 30, pill[0], pill[1], size=10, pad_x=8, height=22)


def make_robustness_heatmap() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    rob = m["robustness"]
    weak = set(rob["weak_slices"])
    order = [
        "gaussian_blur",
        "occlusion",
        "motion_blur",
        "jpeg_q25",
        "downscale_0.5",
        "brightness_contrast",
        "rotate_10",
        "perspective",
    ]
    c = Canvas(1800, 1020)
    glow(c, 420, 420, 520, 360, VIOLET, 28)
    glow(c, 1480, 420, 460, 340, AMBER, 28)
    header(
        c,
        "ROBUSTNESS // 8 SYNTHETIC STRESS SLICES",
        "Frozen validation threshold applied to degraded test images · weak = >1.5x clean slice rate or quality rejection",
        accent=AMBER,
    )
    # Left bars.
    c.rect(70, 150, 1120, 720, fill=DARK_CARD, outline=BORDER, radius=18)
    c.text(104, 176, "SLICE FNMR (all pairs, frozen threshold)", 14, TEXT, bold=True, anchor="la")
    c.text(
        104,
        200,
        "Clean all-pairs baseline 13.25% (quality-passing 13.00%) · scale 0–30%",
        11.8,
        MUTED,
        anchor="la",
    )
    max_v = 0.32
    for i, name in enumerate(order):
        s = rob["slices"][name]
        at = s["at_clean_threshold"]
        y = 238 + i * 75
        is_weak = name in weak
        col = RED if is_weak else LIME
        _bar_row(
            c,
            104,
            y,
            760,
            name,
            f"FMR {pct(at['fmr'])} · quality rejection {pct(s['quality_rejection_rate'])} · detection fail {pct(s['detection_failure_rate'])}",
            at["fnmr"],
            max_v,
            col,
            pct(at["fnmr"]),
            ("WEAK" if is_weak else "OK", AMBER if is_weak else LIME),
        )
    c.dashed(104, 238 + 8 * 75 + 6, 864, 238 + 8 * 75 + 6, BORDER, width=1.0)
    # clean reference line at 13.25% across bars
    ref_x = 104 + 760 * (0.1325 / max_v)
    c.dashed(ref_x, 236, ref_x, 835, TEAL, width=1.4, dash=6, gap=5)
    c.text(ref_x + 6, 218, "clean 13.25%", 10.5, TEAL, bold=True, anchor="la")

    # Right card: rejection + reading.
    c.rect(1230, 150, 500, 330, fill=CARD, outline=AMBER, width=1.6, radius=18)
    c.text(1260, 176, "WHERE QUALITY REJECTS MOST", 13.5, AMBER, bold=True, anchor="la")
    rej_order = sorted(
        order, key=lambda n: rob["slices"][n]["quality_rejection_rate"], reverse=True
    )[:5]
    for i, name in enumerate(rej_order):
        s = rob["slices"][name]
        y = 216 + i * 34
        c.text(1260, y, name, 12.2, TEXT, anchor="la")
        c.text(
            1680,
            y,
            pct(s["quality_rejection_rate"]),
            12.2,
            AMBER,
            bold=True,
            mono=True,
            anchor="ra",
        )
    c.text(1260, 404, "Occlusion also raises detection failure to 1.14%.", 11.8, MUTED, anchor="la")
    c.text(1260, 430, "Gaussian blur: 8.16% of test images rejected.", 11.8, MUTED, anchor="la")

    c.rect(1230, 510, 500, 360, fill=CARD, outline=BORDER, radius=18)
    c.text(1260, 536, "READING", 13.5, CYAN, bold=True, anchor="la")
    lines = [
        "• 7 of 8 slices flagged weak.",
        "• jpeg_q25 is the only slice not flagged.",
        "• Occlusion is the hardest: 29.08% FNMR.",
        "• Motion blur also lifts FMR to 1.65%.",
        "• Every slice is a synthetic degradation",
        "  on test images, not real CCTV/drone data.",
        "• Slice thresholds fitted on the degraded",
        "  slice itself are indicative only.",
    ]
    for i, line in enumerate(lines):
        c.text(1260, 572 + i * 28, line, 12.3, TEXT if line.startswith("•") else MUTED, anchor="la")
    c.text(
        70,
        906,
        "Full slice tables: eval/results/celeba-subset2000-v1/robustness.json and REPORT.md section 6.1.",
        12,
        MUTED,
        anchor="la",
    )
    c.text(
        70,
        976,
        "Synthetic stress only. Real camera, CCTV, hostel-entrance and drone conditions remain unmeasured.",
        12.5,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("robustness_heatmap.png")


def make_fairness_slices() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    fair = m["fairness"]
    flagged = sorted(fair["flagged"], key=lambda r: r["ratio"] or 0, reverse=True)[:10]
    overall = fair["overall"]
    c = Canvas(1800, 960)
    glow(c, 420, 430, 500, 360, PINK, 26)
    glow(c, 1480, 430, 460, 340, TEAL, 26)
    header(
        c,
        "FAIRNESS // COARSE ATTRIBUTE SLICES",
        "40 CelebA attributes · flag when group FNMR or FMR is >1.5× the overall rate · labels are coarse and indicative only",
        accent=PINK,
    )
    # Header counters.
    counters = [
        ("ATTRIBUTES", "40", "coarse CelebA labels", CYAN),
        ("FLAGGED GROUPS", "15", ">1.5× overall FNMR or FMR", AMBER),
        ("OVERALL FNMR", f"{overall['fnmr'] * 100:.2f}%", "frozen threshold 0.371719", PINK),
        ("OVERALL FMR", pct(overall["fmr"], 3), "validation-fitted threshold", VIOLET),
    ]
    for i, (label, value, sub, col) in enumerate(counters):
        x = 70 + i * 418
        c.rect(x, 150, 398, 112, fill=CARD, outline=col, width=1.4, radius=16)
        c.text(x + 20, 168, label, 11.5, MUTED, bold=True, anchor="la")
        c.text(x + 20, 190, value, 32, col, bold=True, anchor="la")
        c.text(x + 20, 234, sub, 10.8, MUTED, mono=True, anchor="la")

    c.rect(70, 290, 1660, 540, fill=DARK_CARD, outline=BORDER, radius=18)
    c.text(
        104, 316, "TOP 10 FLAGGED GROUPS // RATIO TO OVERALL RATE", 14, TEXT, bold=True, anchor="la"
    )
    c.text(
        104,
        340,
        "Bar = group rate ÷ overall rate · value shown is raw group rate · n = pair count in that group",
        11.8,
        MUTED,
        anchor="la",
    )
    max_ratio = 3.4
    for i, row in enumerate(flagged):
        col_i = i // 5
        row_i = i % 5
        x = 104 + col_i * 810
        y = 380 + row_i * 86
        is_fmr = row["metric"] == "fmr"
        col = AMBER if is_fmr else PINK
        ratio = float(row["ratio"] or 0)
        label = f"{row['attribute'].replace('_', ' ')} · {row['group']} · {row['metric'].upper()}"
        c.text(x, y, label, 12.8, TEXT, bold=True, anchor="la")
        c.rect(x, y + 24, 600, 14, fill=(13, 24, 44), outline=BORDER, width=1.0, radius=7)
        w = max(4, 600 * min(1.0, ratio / max_ratio))
        c.rect(x, y + 24, w, 14, fill=col, outline=col, radius=7)
        c.text(x + 760, y - 2, f"×{ratio:.2f}", 22, col, bold=True, anchor="ra")
        overall_txt = (
            f"{row['overall'] * 100:.2f}%" if not is_fmr else f"{row['overall'] * 100:.3f}%"
        )
        c.text(
            x,
            y + 46,
            f"group {row['value'] * 100:.2f}% · overall {overall_txt} · n={row['n_pairs']:,}",
            11.0,
            MUTED,
            mono=True,
            anchor="la",
        )
    c.text(
        70,
        858,
        "All flagged groups are in eval/results/celeba-subset2000-v1/metrics.json (fairness.flagged). No demographic fairness claim is made from coarse labels.",
        12,
        MUTED,
        anchor="la",
    )
    c.text(
        70,
        908,
        "Fairness is indicative only; real consent-based demographic evaluation is still required.",
        12.5,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("fairness_slices.png")


def make_efficiency_gauges() -> None:
    m = load("celeba-subset2000-v1/metrics.json")
    bench = load("bench/bench.json")
    res = m["resources"]
    lat = m["latency"]["total_ms"]
    cards = [
        (
            "LATENCY p95",
            f"{lat['p95']:.2f}",
            "ms",
            lat["p95"] / 80.0,
            "≤ 80 ms",
            "30% of budget",
            CYAN,
            "200 test faces · p50 21.19 ms · 2 ORT threads",
        ),
        (
            "MATCHING @ 10k",
            f"{bench['matching_ms']['10000']['p95_ms']:.2f}",
            "ms",
            bench["matching_ms"]["10000"]["p95_ms"] / 5.0,
            "≤ 5 ms",
            "0.4% of budget",
            VIOLET,
            "benchmark p95 · p50 0.018 ms · pre-normalized matmul",
        ),
        (
            "MODEL FOOTPRINT",
            f"{res['model_size_mb']:.2f}",
            "MB",
            res["model_size_mb"] / 40.0,
            "≤ 40 MB",
            "97% of budget",
            PINK,
            "FP32 ONNX · YuNet 0.233 + SFace 38.696 MB",
        ),
        (
            "PEAK RSS",
            f"{res['rss_mb_gate']:.2f}",
            "MB",
            res["rss_mb_gate"] / 800.0,
            "≤ 800 MB",
            "35% of budget",
            LIME,
            "single-process probe · benchmark 278.75 MB",
        ),
        (
            "THROUGHPUT",
            f"{res['capacity_faces_per_s_single_process_estimate']:.2f}",
            "faces/s",
            res["capacity_faces_per_s_single_process_estimate"] / 24.0,
            "≥ 24 faces/s",
            "192% of target",
            AMBER,
            "single-process estimate · excludes tracking/DB/network",
        ),
    ]
    c = Canvas(1800, 900)
    glow(c, 380, 440, 500, 340, CYAN, 26)
    glow(c, 1460, 430, 480, 330, VIOLET, 26)
    header(
        c,
        "EFFICIENCY // CPU-FIRST GAUGES",
        "Measured on AMD Ryzen 7 8840HS · 16 logical cores · 30.63 GB RAM · ONNX Runtime 1.32.0 · CPU only",
        accent=CYAN,
    )
    for i, (label, value, unit, frac, target, caption, col, sub) in enumerate(cards):
        x = 70 + i * 334
        y = 160
        c.rect(x, y, 314, 520, fill=CARD, outline=col, width=1.6, radius=20)
        c.rect(x, y, 314, 6, fill=col, outline=col, radius=3)
        c.text(x + 157, y + 38, label, 13.5, TEXT, bold=True, anchor="mm")
        cx, cy, r, track = x + 157, y + 190, 100, 16
        arc(c, cx, cy, r, 0, 360, (22, 34, 58), track)
        span = min(1.0, max(0.0, frac)) * 360.0
        if span > 1:
            arc(c, cx, cy, r, -90, -90 + span, col, track)
        c.text(cx, cy - 10, value, 38 if len(value) <= 5 else 30, col, bold=True, anchor="mm")
        c.text(cx, cy + 28, unit, 12.5, MUTED, mono=True, anchor="mm")
        c.pill(cx - 38, y + 312, "PASS", LIME, size=11.5, pad_x=12, height=26)
        c.text(cx, y + 365, f"target {target}", 13, TEXT, bold=True, anchor="mm")
        c.text(cx, y + 388, caption, 11.5, MUTED, bold=True, anchor="mm")
        c.rect(x + 16, y + 420, 282, 76, fill=DARKER, outline=BORDER, radius=12)
        # wrap sub into two lines
        words = sub.split(" · ")
        if len(words) > 2:
            lines = [" · ".join(words[:2]), " · ".join(words[2:])]
        elif len(words) == 2:
            lines = [words[0], words[1]]
        else:
            lines = [sub]
        for j, line in enumerate(lines[:2]):
            c.text(x + 157, y + 446 + j * 22, line, 10.8, MUTED, mono=True, anchor="mm")
    c.text(
        70,
        742,
        "Latency = detect + quality gate + align + embed (single process, excludes I/O/tracking/DB). Throughput is an estimate, not a 30-minute live-stream soak.",
        12.2,
        MUTED,
        anchor="la",
    )
    c.text(
        70,
        786,
        "Efficiency targets PASS on the target CPU. The accuracy gate still MISSES — speed is not a substitute for accuracy.",
        13,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.text(
        70,
        850,
        "Source: eval/results/celeba-subset2000-v1/metrics.json (resources, latency) + eval/results/bench/bench.json (matching).",
        11.8,
        MUTED,
        mono=True,
        anchor="la",
    )
    c.save("efficiency_gauges.png")


def make_comparison_matrix() -> None:
    c = Canvas(1800, 980)
    glow(c, 420, 420, 520, 350, CYAN, 30)
    glow(c, 1480, 420, 480, 340, PINK, 26)
    header(
        c,
        "MODEL & DATA COMPARISON MATRIX",
        "What is measured, what is ready, and what is blocked · no unmeasured challenger is shown as a result",
        accent=VIOLET,
    )
    cols = [
        ("SLOT / MODEL", 96),
        ("ROLE + STATUS", 620),
        ("MEASURED EVIDENCE", 1030),
        ("DECISION", 1540),
    ]
    y0 = 160
    c.rect(70, y0, 1660, 48, fill=CARD_2, outline=BORDER, radius=10)
    for label, x in cols:
        c.text(x, y0 + 15, label, 12.2, MUTED, bold=True, anchor="la")
    rows = [
        (
            "YuNet 2023mar + SFace 2021dec",
            "Baseline · measured subset2000-v1",
            "FNMR@1e-3 13.76% (miss ≤5%) · rank-1 91.65% · p95 24.05 ms",
            "GATE MISS · NOT DEPLOYED",
            RED,
        ),
        (
            "SCRFD-500M detector",
            "Challenger · not evaluated",
            "No measured numbers yet",
            "NOT RUN",
            SLATE,
        ),
        (
            "MobileFaceNet + ArcFace (128-d)",
            "Fine-tune · script + notebook ready",
            "No checkpoint/ONNX exists yet",
            "BLOCKED_ON_USER",
            AMBER,
        ),
        (
            "INT8 quantisation",
            "Optimisation · not started",
            "No footprint/accuracy delta yet",
            "ONLY AFTER PASS",
            SLATE,
        ),
        (
            "Consented Stage-2 set",
            "Data · tooling ready, not collected",
            "No consented images collected yet",
            "PRIVACY REVIEW",
            VIOLET,
        ),
        (
            "LFW sanity benchmark",
            "Public sanity · skipped",
            "Terms unclear · official site unreachable",
            "SKIPPED",
            SLATE,
        ),
    ]
    for i, (model, role, evidence, decision, col) in enumerate(rows):
        y = y0 + 62 + i * 94
        c.rect(70, y, 1660, 80, fill=CARD if i % 2 == 0 else DARK_CARD, outline=BORDER, radius=12)
        c.rect(70, y, 5, 80, fill=col, outline=col, radius=2)
        c.text(96, y + 24, model, 16, TEXT, bold=True, anchor="la")
        c.text(
            96,
            y + 50,
            "OpenCV Zoo ONNX" if i == 0 else ("128-d · 38.70 MB" if i in (2, 3) else "—"),
            11.5,
            MUTED,
            mono=True,
            anchor="la",
        )
        c.text(620, y + 30, role, 13, MUTED, anchor="la")
        c.text(1030, y + 30, evidence, 13, TEXT, anchor="la")
        c.pill(1540, y + 24, decision, col, size=10.8, pad_x=10, height=27)
    c.text(
        70,
        808,
        "Winner so far: none for accuracy. YuNet + SFace is the only measured baseline and it fails the primary FNMR gate; it is kept as the reference, not a deployment candidate.",
        13,
        TEXT,
        bold=True,
        anchor="la",
    )
    c.text(
        70,
        852,
        "Pinned model hashes verified: YuNet 8f2383e4… · SFace 0ba9fbfa… · both Apache-2.0 (OpenCV Zoo).",
        12,
        MUTED,
        mono=True,
        anchor="la",
    )
    c.text(
        70,
        906,
        "Next move: approve GPU fine-tune (Colab/Kaggle T4) or request detector / per-profile calibration attempts. Log each attempt before changing the pointer.",
        12.2,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("comparison_matrix.png")


def make_all() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_hero_futuristic()
    make_mission_control()
    make_verification_dashboard()
    make_decision_flow()
    make_robustness_heatmap()
    make_fairness_slices()
    make_efficiency_gauges()
    make_comparison_matrix()
    print("wrote futuristic README visuals to docs/assets/readme/")


if __name__ == "__main__":
    make_all()
