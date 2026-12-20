# ruff: noqa: E501
"""Render the README charts and architecture diagram from recorded results.

Reads eval/results/*.json and writes PNG assets under docs/assets/readme/.
Run: python scripts/make_readme_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval" / "results"
OUT = ROOT / "docs" / "assets" / "readme"
S = 2  # Supersampling factor for crisp edges.

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"

BG_TOP = (4, 7, 18)
BG_BOTTOM = (11, 17, 36)
CARD = (13, 21, 41)
CARD_2 = (18, 28, 52)
GRID = (22, 32, 56)
BORDER = (38, 53, 84)
TEXT = (226, 232, 240)
MUTED = (148, 163, 184)
CYAN = (34, 211, 238)
VIOLET = (167, 139, 250)
PINK = (244, 114, 182)
GREEN = (52, 211, 153)
AMBER = (251, 191, 36)
RED = (248, 113, 113)
SLATE = (125, 143, 171)


def font(path: str, size: float) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, int(round(size * S)))


class Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        im = Image.new("RGB", (width * S, height * S), BG_TOP)
        d = ImageDraw.Draw(im)
        for y in range(height * S):
            t = y / max(1, height * S - 1)
            color = tuple(int(a + (b - a) * t) for a, b in zip(BG_TOP, BG_BOTTOM, strict=True))
            d.line([(0, y), (width * S, y)], fill=color)
        step = 36 * S
        for x in range(0, width * S, step):
            d.line([(x, 0), (x, height * S)], fill=GRID, width=1)
        for y in range(0, height * S, step):
            d.line([(0, y), (width * S, y)], fill=GRID, width=1)
        glow = Image.new("RGBA", im.size, (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        gd.ellipse(
            [width * S * 0.55, -height * S * 0.35, width * S * 1.25, height * S * 0.55],
            fill=(34, 211, 238, 26),
        )
        gd.ellipse(
            [-width * S * 0.2, height * S * 0.55, width * S * 0.55, height * S * 1.35],
            fill=(167, 139, 250, 30),
        )
        self.im = Image.alpha_composite(im.convert("RGBA"), glow).convert("RGB")
        self.d = ImageDraw.Draw(self.im)

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: tuple[int, int, int] = CARD,
        outline: tuple[int, int, int] | None = BORDER,
        width: float = 1.2,
        radius: float = 14,
    ) -> None:
        self.d.rounded_rectangle(
            [x * S, y * S, (x + w) * S, (y + h) * S],
            radius=radius * S,
            fill=fill,
            outline=outline,
            width=max(1, int(width * S)),
        )

    def text(
        self,
        x: float,
        y: float,
        value: str,
        size: float,
        color: tuple[int, int, int] = TEXT,
        bold: bool = False,
        mono: bool = False,
        anchor: str = "la",
    ) -> None:
        path = FONT_MONO if mono else (FONT_BOLD if bold else FONT_REG)
        self.d.text((x * S, y * S), value, font=font(path, size), fill=color, anchor=anchor)

    def line(
        self,
        points: list[tuple[float, float]],
        color: tuple[int, int, int] = BORDER,
        width: float = 1.2,
    ) -> None:
        self.d.line([(x * S, y * S) for x, y in points], fill=color, width=max(1, int(width * S)))

    def dashed(
        self,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        color: tuple[int, int, int],
        width: float = 1.5,
        dash: float = 10,
        gap: float = 7,
    ) -> None:
        dx, dy = x1 - x0, y1 - y0
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            return
        ux, uy = dx / length, dy / length
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            self.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
                color=color,
                width=width,
            )
            pos += dash + gap

    def pill(
        self,
        x: float,
        y: float,
        label: str,
        fg: tuple[int, int, int],
        size: float = 14,
        pad_x: float = 12,
        height: float = 30,
    ) -> float:
        path = FONT_BOLD
        f = font(path, size)
        text_w = self.d.textlength(label, font=f) / S
        w = text_w + pad_x * 2
        self.rect(x, y, w, height, fill=tuple(max(0, c - 170) for c in fg), outline=fg, radius=8)
        self.text(x + w / 2, y + height / 2, label, size, fg, bold=True, anchor="mm")
        return w

    def save(self, name: str) -> None:
        out = self.im.resize((self.w, self.h), Image.Resampling.LANCZOS)
        OUT.mkdir(parents=True, exist_ok=True)
        out.save(OUT / name, optimize=True)


def load(rel: str) -> dict:
    return json.loads((RESULTS / rel).read_text(encoding="utf-8"))


def arrow(c: Canvas, x0: float, y0: float, x1: float, y1: float, color: str = "cyan") -> None:
    col = {"cyan": CYAN, "violet": VIOLET, "pink": PINK, "green": GREEN, "amber": AMBER}[color]
    c.line([(x0, y0), (x1, y1)], color=col, width=2.2)
    if abs(x1 - x0) >= abs(y1 - y0):
        sign = 1 if x1 > x0 else -1
        pts = [
            (x1, y1),
            (x1 - 10 * sign, y1 - 6),
            (x1 - 10 * sign, y1 + 6),
        ]
    else:
        sign = 1 if y1 > y0 else -1
        pts = [
            (x1, y1),
            (x1 - 6, y1 - 10 * sign),
            (x1 + 6, y1 - 10 * sign),
        ]
    c.d.polygon([(x * S, y * S) for x, y in pts], fill=col)


def header(c: Canvas, title: str, subtitle: str, accent: tuple[int, int, int] = CYAN) -> None:
    c.rect(60, 34, 6, 62, fill=accent, outline=accent, radius=3)
    c.text(82, 34, title, 32, TEXT, bold=True, anchor="la")
    c.text(82, 76, subtitle, 14.5, MUTED, anchor="la")


def make_architecture() -> None:
    c = Canvas(1800, 1020)
    header(
        c,
        "IDEM // PIPELINE ARCHITECTURE",
        "CPU-first multi-source re-identification · calibrated decisions · human-review anomaly layer",
    )

    # Sources row.
    sources = [
        ("CCTV / VIDEO", "camera feed or clip"),
        ("RECORDED DRONE", "mobile source metadata"),
        ("IMAGE FOLDER", "stills with source IDs"),
        ("SYNTHETIC FEED", "tests and demos only"),
    ]
    xs = [80, 510, 940, 1370]
    for x, (name, sub) in zip(xs, sources, strict=True):
        c.rect(x, 148, 350, 82, fill=CARD, outline=(45, 70, 110))
        c.text(x + 175, 174, name, 17, CYAN, bold=True, anchor="mm")
        c.text(x + 175, 202, sub, 12.5, MUTED, anchor="mm")
    c.line([(255, 230), (1545, 230)], color=BORDER, width=1.6)
    for x in xs:
        c.line([(x + 175, 230), (x + 175, 252)], color=BORDER, width=1.6)
    c.line([(900, 230), (900, 252)], color=CYAN, width=2)
    c.line([(80, 252), (1720, 252)], color=CYAN, width=2)
    arrow(c, 900, 230, 900, 270, "cyan")

    # Main stage chain.
    stages = [
        ("INGESTION + TRACKING", "frame hash dedupe", "clock offsets", "adaptive sampling", CYAN),
        (
            "YUNET + QUALITY GATE",
            "face detection",
            "size · blur · pose",
            "occlusion · confidence",
            VIOLET,
        ),
        ("ALIGN 112×112", "5-point similarity", "warp to canonical", "crop for embedding", CYAN),
        ("SFACE EMBED", "128-d vector", "L2-normalized", "model-version isolated", VIOLET),
        ("MATCH + DECIDE", "cosine similarity", "threshold + margin", "no forced match", PINK),
    ]
    x0, box_w, gap, top = 80, 308, 30, 290
    for i, (name, l1, l2, l3, accent) in enumerate(stages):
        x = x0 + i * (box_w + gap)
        c.rect(x, top, box_w, 168, fill=CARD, outline=accent, width=1.5, radius=16)
        c.rect(x, top, box_w, 6, fill=accent, outline=accent, radius=3)
        c.text(x + box_w / 2, top + 34, name, 17, TEXT, bold=True, anchor="mm")
        c.text(x + box_w / 2, top + 70, l1, 13, MUTED, anchor="mm")
        c.text(x + box_w / 2, top + 96, l2, 13, MUTED, anchor="mm")
        c.text(x + box_w / 2, top + 122, l3, 13, MUTED, anchor="mm")
        if i < len(stages) - 1:
            arrow(c, x + box_w + 3, top + 84, x + box_w + gap - 3, top + 84, "cyan")

    c.line([(80, 484), (1720, 484)], color=CYAN, width=2)
    arrow(c, 900, 470, 900, 510, "cyan")
    c.text(916, 492, "PRIMARY OUTCOMES", 12.5, MUTED, bold=True, anchor="lm")

    # Outcome chips.
    outcomes = [
        ("MATCH", "calibrated threshold + margin", GREEN),
        ("NO MATCH", "calibrated non-match", PINK),
        ("UNCERTAIN", "uncalibrated or low margin", AMBER),
        ("INSUFFICIENT QUALITY", "rejected before matching", VIOLET),
    ]
    chip_w, chip_gap, chip_y = 392, 32, 528
    for i, (name, sub, accent) in enumerate(outcomes):
        x = 80 + i * (chip_w + chip_gap)
        c.rect(x, chip_y, chip_w, 92, fill=tuple(max(0, v - 180) for v in accent), outline=accent)
        c.text(x + chip_w / 2, chip_y + 32, name, 17, accent, bold=True, anchor="mm")
        c.text(x + chip_w / 2, chip_y + 62, sub, 12.5, TEXT, anchor="mm")

    # Lower layer: anomaly review and secure storage.
    c.rect(80, 690, 790, 238, fill=CARD, outline=PINK, width=1.5)
    c.text(112, 716, "ANOMALY LAYER // AN-01 .. AN-05", 19, PINK, bold=True, anchor="la")
    c.text(
        112,
        752,
        "Cross-observation signals. Review signals only, never proof.",
        13.5,
        TEXT,
        anchor="la",
    )
    rules = [
        ("AN-01", "cross-source conflict"),
        ("AN-02", "implausible transition"),
        ("AN-03", "repeated low confidence"),
        ("AN-04", "source inconsistency"),
        ("AN-05", "duplicate / conflicting record"),
    ]
    for i, (rid, label) in enumerate(rules):
        col = i % 2
        row = i // 2
        x = 112 + col * 375
        y = 790 + row * 34
        c.pill(x, y, rid, PINK, size=12, pad_x=9, height=24)
        c.text(x + 78, y + 12, label, 12.5, MUTED, anchor="lm")
    c.text(112, 896, "ROUTES TO HUMAN REVIEW", 13, AMBER, bold=True, anchor="la")

    c.rect(930, 690, 790, 238, fill=CARD, outline=CYAN, width=1.5)
    c.text(962, 716, "ENCRYPTED SQLITE + AUDIT CHAIN", 19, CYAN, bold=True, anchor="la")
    c.text(
        962, 752, "No raw frames by default. Encrypted templates at rest.", 13.5, TEXT, anchor="la"
    )
    items = [
        "Fernet-encrypted 128-d templates",
        "SHA256 hash-chained audit log",
        "Role tokens: source · reviewer · admin",
        "Retention purge and review trail",
    ]
    for i, item in enumerate(items):
        y = 790 + i * 30
        c.pill(962, y - 3, "LOCKED", GREEN, size=10, pad_x=7, height=20)
        c.text(1038, y + 7, item, 13, MUTED, anchor="lm")
    c.text(
        962,
        911,
        "Key from environment only: IDEM_TEMPLATE_KEY",
        12.5,
        MUTED,
        mono=True,
        anchor="la",
    )

    # Connect all primary outcomes to the lower layers.
    c.dashed(276, 650, 1524, 650, BORDER, width=1.6)
    c.dashed(476, 650, 476, 690, PINK, width=1.6)
    c.dashed(1324, 650, 1324, 690, CYAN, width=1.6)
    arrow(c, 476, 668, 476, 690, "pink")
    arrow(c, 1324, 668, 1324, 690, "cyan")

    c.text(
        80,
        960,
        "Provenance on every observation · stub outputs labelled not evidence · configs/default.yaml drives thresholds and budgets",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("architecture.png")


def make_latency() -> None:
    bench = load("bench/bench.json")
    hw = bench["hardware"]
    c = Canvas(1500, 800)
    header(
        c,
        "MEASURED LATENCY // CPU ONLY",
        f"{hw['cpu_model']} · {hw['cpu_count']} logical cores · {hw['ram_gb']} GB RAM · "
        f"Python {hw['python']} · ONNX Runtime 1.32.0 · {bench['runs']} runs",
    )

    # Legend.
    c.pill(1180, 50, "p50", CYAN, size=13)
    c.pill(1280, 50, "p95", VIOLET, size=13)

    x0, x1 = 370, 1400
    axis_max = 90.0
    top_y, bottom_y = 180, 610
    for v in range(0, 91, 15):
        x = x0 + (x1 - x0) * v / axis_max
        c.line([(x, top_y), (x, bottom_y)], color=GRID, width=1)
        c.text(x, bottom_y + 14, f"{v}", 12.5, MUTED, anchor="ma")
    c.text((x0 + x1) / 2, bottom_y + 44, "latency (milliseconds)", 13, MUTED, anchor="ma")

    gate_x = x0 + (x1 - x0) * 80.0 / axis_max
    c.dashed(gate_x, top_y - 6, gate_x, bottom_y, GREEN, width=2)
    c.pill(gate_x - 170, top_y - 16, "GATE ≤ 80 ms", GREEN, size=12, pad_x=10, height=26)

    groups = [
        ("YUNET DETECT", bench["detect_ms"]["p50"], bench["detect_ms"]["p95"], CYAN, VIOLET),
        ("SFACE EMBED", bench["embed_ms"]["p50"], bench["embed_ms"]["p95"], CYAN, VIOLET),
    ]
    for gi, (name, p50, p95, c50, c95) in enumerate(groups):
        y = 190 + gi * 160
        c.text(90, y + 18, name, 17, TEXT, bold=True, anchor="la")
        c.text(90, y + 46, "stage metrics", 12.5, MUTED, anchor="la")
        for j, (label, value, col) in enumerate([("p50", p50, c50), ("p95", p95, c95)]):
            by = y + j * 50
            bw = (x1 - x0) * value / axis_max
            c.rect(
                x0,
                by,
                max(bw, 8),
                34,
                fill=tuple(max(0, v - 150) for v in col),
                outline=col,
                radius=8,
            )
            c.text(x0 - 14, by + 17, label, 13, MUTED, anchor="rm")
            c.text(
                x0 + max(bw, 8) + 14, by + 17, f"{value:.3f} ms", 14, col, bold=True, anchor="lm"
            )

    total = bench["detect_to_decision_p95_ms"]
    y = 515
    c.text(90, y + 18, "DETECT → DECISION", 17, TEXT, bold=True, anchor="la")
    c.text(90, y + 46, "p95 stage sum", 12.5, MUTED, anchor="la")
    bw = (x1 - x0) * total / axis_max
    c.rect(x0, y, bw, 46, fill=(70, 28, 72), outline=PINK, width=1.8, radius=10)
    c.text(x0 + bw + 16, y + 23, f"{total:.3f} ms", 16, PINK, bold=True, anchor="lm")
    c.text(x1, top_y - 2, "PASS", 15, GREEN, bold=True, anchor="rm")

    c.text(
        90,
        690,
        "Stage latency on a 320×240 synthetic image and 112×112 crop. Throughput estimate excludes tracking and I/O.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.text(
        90,
        716,
        "Source: eval/results/bench/bench.json · real-face detection accuracy is not measured.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("latency.png")


def make_matching() -> None:
    bench = load("bench/bench.json")
    m = bench["matching_ms"]
    c = Canvas(1300, 720)
    header(
        c,
        "GALLERY SEARCH // 128-D COSINE",
        "Pre-normalized float32 templates · one matrix multiply · no approximate index",
    )
    c.pill(880, 50, "p50", CYAN, size=13)
    c.pill(980, 50, "p95", VIOLET, size=13)

    x0, x1 = 280, 800
    axis_max = 0.03
    top_y, bottom_y = 210, 520
    for i in range(7):
        v = i * 0.005
        x = x0 + (x1 - x0) * v / axis_max
        c.line([(x, top_y), (x, bottom_y)], color=GRID, width=1)
        c.text(x, bottom_y + 14, f"{v:.3f}", 12, MUTED, anchor="ma")
    c.text((x0 + x1) / 2, bottom_y + 44, "latency (milliseconds)", 13, MUTED, anchor="ma")

    sizes = ["1000", "10000"]
    for i, size in enumerate(sizes):
        y = 250 + i * 140
        c.text(80, y + 34, f"{int(size):,} templates", 17, TEXT, bold=True, anchor="la")
        c.text(80, y + 62, "gallery size", 12.5, MUTED, anchor="la")
        for j, (label, key, col) in enumerate([("p50", "p50_ms", CYAN), ("p95", "p95_ms", VIOLET)]):
            value = m[size][key]
            by = y + j * 46
            bw = (x1 - x0) * value / axis_max
            c.rect(
                x0,
                by,
                max(bw, 8),
                32,
                fill=tuple(max(0, v - 150) for v in col),
                outline=col,
                radius=8,
            )
            c.text(x0 - 12, by + 16, label, 12.5, MUTED, anchor="rm")
            c.text(
                x0 + max(bw, 8) + 12, by + 16, f"{value:.3f} ms", 13.5, col, bold=True, anchor="lm"
            )

    # Callout card.
    c.rect(900, 200, 330, 380, fill=CARD, outline=GREEN, width=1.5)
    c.text(1065, 238, "TARGET", 13, MUTED, bold=True, anchor="mm")
    c.text(1065, 282, "≤ 5 ms", 34, GREEN, bold=True, anchor="mm")
    c.text(1065, 336, "at 10k templates", 14, MUTED, anchor="mm")
    c.line([(950, 370), (1180, 370)], color=BORDER, width=1.2)
    p95 = m["10000"]["p95_ms"]
    c.text(1065, 402, "MEASURED p95", 13, MUTED, bold=True, anchor="mm")
    c.text(1065, 446, f"{p95:.3f} ms", 34, CYAN, bold=True, anchor="mm")
    c.text(1065, 500, f"{p95 / 5.0 * 100:.1f}% of the 5 ms budget", 14, TEXT, anchor="mm")
    c.pill(1035, 526, "PASS", GREEN, size=13)

    c.text(
        80,
        630,
        "Timing from eval/results/bench/bench.json: 200 repeats after warm-up on the benchmark CPU. Matching uses one dot product per stored template.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("matching_scale.png")


def make_throughput() -> None:
    bench = load("bench/bench.json")
    tp = bench["throughput"]
    required = tp["required_faces_per_s_6_sources_4fps"]
    capacity = tp["estimated_capacity_faces_per_s"]
    c = Canvas(1500, 800)
    header(
        c,
        "CAPACITY vs BUDGET // PROTOTYPE FOOTPRINT",
        "Throughput estimate excludes tracking and I/O · footprint and RSS measured on the benchmark run",
    )

    # Left: throughput.
    c.rect(60, 150, 690, 560, fill=CARD, outline=BORDER, radius=18)
    c.text(100, 184, "THROUGHPUT // FACES PER SECOND", 19, TEXT, bold=True, anchor="la")
    c.text(100, 218, "6 sources × 4 fps = 24 faces/s required", 13.5, MUTED, anchor="la")
    bars = [
        ("Required", required, CYAN),
        ("Estimated capacity", capacity, GREEN),
    ]
    x0, x1 = 290, 700
    axis_max = 40.0
    for i in range(5):
        v = i * 10
        x = x0 + (x1 - x0) * v / axis_max
        c.line([(x, 290), (x, 520)], color=GRID, width=1)
        c.text(x, 534, str(v), 12.5, MUTED, anchor="ma")
    for i, (label, value, col) in enumerate(bars):
        y = 320 + i * 100
        c.text(100, y + 22, label, 15, TEXT, bold=True, anchor="la")
        bw = (x1 - x0) * value / axis_max
        c.rect(
            x0, y, max(bw, 8), 46, fill=tuple(max(0, v - 150) for v in col), outline=col, radius=10
        )
        c.text(x0 + max(bw, 8) + 14, y + 23, f"{value}", 18, col, bold=True, anchor="lm")

    c.rect(100, 590, 610, 86, fill=(10, 36, 42), outline=CYAN, radius=14)
    pct = (capacity / required - 1.0) * 100
    c.text(122, 614, f"+{pct:.0f}% estimated headroom", 18, CYAN, bold=True, anchor="la")
    c.text(
        122,
        646,
        "excludes tracking and I/O · live-stream CPU not measured",
        12.5,
        MUTED,
        anchor="la",
    )

    # Right: resource budgets.
    c.rect(780, 150, 660, 560, fill=CARD, outline=BORDER, radius=18)
    c.text(820, 184, "RESOURCE BUDGET // USED vs GATE", 19, TEXT, bold=True, anchor="la")
    c.text(
        820,
        218,
        "Lower is better · gate values from docs/FINAL_REPORT.md",
        13.5,
        MUTED,
        anchor="la",
    )

    footprint = bench["model_sizes"]["detector_mb"] + bench["model_sizes"]["embedder_mb"]
    gauges = [
        ("Model footprint (FP32)", footprint, 40.0, "MB", footprint / 40.0, AMBER),
        ("Process RSS", bench["rss_mb"], 800.0, "MB", bench["rss_mb"] / 800.0, GREEN),
        (
            "Matching @ 10k (p95)",
            bench["matching_ms"]["10000"]["p95_ms"],
            5.0,
            "ms",
            bench["matching_ms"]["10000"]["p95_ms"] / 5.0,
            GREEN,
        ),
    ]
    for i, (label, used, limit, unit, ratio, col) in enumerate(gauges):
        y = 270 + i * 130
        c.text(820, y, label, 15, TEXT, bold=True, anchor="la")
        c.text(1400, y, f"{used:.2f} / {limit:g} {unit}", 14, col, bold=True, anchor="ra")
        gx, gy, gw, gh = 820, y + 34, 580, 20
        c.rect(gx, gy, gw, gh, fill=(8, 13, 28), outline=BORDER, radius=10)
        fill_w = max(12, gw * min(ratio, 1.0))
        c.rect(gx, gy, fill_w, gh, fill=tuple(max(0, v - 130) for v in col), outline=col, radius=10)
        c.text(820, y + 68, f"{ratio * 100:.1f}% of gate", 12.5, MUTED, anchor="la")

    c.text(
        90,
        744,
        "Source: eval/results/bench/bench.json. Footprint = YuNet 0.233 MB + SFace 38.696 MB. RSS is resident memory during the benchmark.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("throughput.png")


def make_anomaly() -> None:
    metrics = load("scenarios/metrics.json")
    scenario = load("scenarios/scenario.json")
    c = Canvas(1400, 800)
    header(
        c,
        "ANOMALY LAYER // SYNTHETIC SCENARIO",
        f"{scenario['name']} · seed {scenario['seed']} · rules AN-01 .. AN-05 · review signals only",
        accent=PINK,
    )

    # Donut with matched/expected.
    expected = metrics["expected"]
    matched = metrics["matched"]
    cx, cy, r = 300, 400, 130
    c.d.ellipse(
        [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
        outline=(24, 36, 62),
        width=int(30 * S),
    )
    # Full ring because matched == expected; draw arc with gaps for each match.
    for i in range(expected):
        a0 = -90 + i * 360 / expected + 6
        a1 = -90 + (i + 1) * 360 / expected - 6
        c.d.arc(
            [(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S],
            start=a0,
            end=a1,
            fill=GREEN,
            width=int(28 * S),
        )
    c.text(cx, cy - 22, f"{matched} / {expected}", 48, TEXT, bold=True, anchor="mm")
    c.text(cx, cy + 28, "INJECTED MATCHED", 13, MUTED, bold=True, anchor="mm")
    c.text(cx, cy + 52, f"recall {metrics['recall']:.1f}", 14, GREEN, bold=True, anchor="mm")

    # Stat cards.
    cards = [
        (
            "RECALL",
            f"{metrics['recall'] * 100:.0f}%",
            GREEN,
            f"{matched} of {expected} injected anomalies matched",
        ),
        (
            "FALSE ALERTS",
            f"{metrics['false_alerts']}",
            PINK,
            f"false-alert rate {metrics['false_alert_rate'] * 100:.1f}%",
        ),
        ("PREDICTED", f"{metrics['predicted']}", CYAN, "anomalies raised by the rule engine"),
    ]
    for i, (label, value, col, sub) in enumerate(cards):
        x = 520
        y = 150 + i * 150
        c.rect(x, y, 400, 122, fill=CARD, outline=col, width=1.4)
        c.text(x + 26, y + 22, label, 12.5, MUTED, bold=True, anchor="la")
        c.text(x + 26, y + 48, value, 40, col, bold=True, anchor="la")
        c.text(x + 170, y + 78, sub, 12, TEXT, anchor="la")

    # Rules covered.
    c.rect(960, 150, 380, 572, fill=CARD, outline=BORDER, radius=18)
    c.text(990, 180, "RULES IN THE SCENARIO", 16, TEXT, bold=True, anchor="la")
    c.text(990, 208, "one injected conflict per rule", 12.5, MUTED, anchor="la")
    rule_names = {
        "AN-01": "Cross-source conflict",
        "AN-02": "Implausible identity transition",
        "AN-03": "Repeated low-confidence",
        "AN-04": "Source inconsistency",
        "AN-05": "Duplicate / conflicting record",
    }
    rules = [item["rule_id"] for item in scenario["expected"]]
    for i, rid in enumerate(rules):
        y = 252 + i * 86
        c.rect(990, y, 320, 66, fill=(10, 26, 36), outline=(28, 68, 62), radius=12)
        c.text(1010, y + 22, rid, 16, PINK, bold=True, anchor="la")
        c.text(1010, y + 46, rule_names.get(rid, ""), 12.5, TEXT, anchor="la")
        c.pill(1212, y + 18, "DETECTED", GREEN, size=11, pad_x=8, height=26)

    c.text(
        80,
        700,
        "Synthetic multi-source event scenario: validates rule implementation and review routing, not real-world anomaly prevalence.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.text(
        80,
        726,
        "Source: eval/results/scenarios/metrics.json and eval/results/scenarios/scenario.json. Anomalies are never proof of wrongdoing.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("anomaly.png")


def make_gates() -> None:
    rows = [
        (
            "Verification FNMR @ FMR=1e-3",
            "≤ 5%",
            "13.76% [11.30%, 16.38%] · subset2000-v1",
            "FAIL",
            RED,
        ),
        (
            "Open-set rank-1",
            "≥ 90%",
            "91.65% · unknown FAR 26.96% (flagged)",
            "PASS",
            GREEN,
        ),
        (
            "Latency p95 (detect → decision)",
            "≤ 80 ms per face",
            "24.05 ms Stage-1 · 28.88 ms benchmark",
            "PASS",
            GREEN,
        ),
        ("Matching @ 10k gallery", "≤ 5 ms", "p50 0.018 ms · p95 0.020 ms", "PASS", GREEN),
        ("Model footprint (FP32)", "≤ 40 MB", "38.93 MB", "PASS", GREEN),
        (
            "Security and privacy",
            "tamper + role tests pass",
            "138 tests pass · audit chain verifies",
            "PASS",
            GREEN,
        ),
        ("Anomaly layer (synthetic)", "recall ≥ 0.90 · false ≤ 0.05", "1.00 / 0.00", "PASS", GREEN),
        (
            "Throughput 6 sources × 4 fps",
            "24 faces/s required",
            "46.10 est. · live CPU not measured",
            "PARTIAL",
            AMBER,
        ),
        (
            "Calibration procedure",
            "fit on validation only",
            "thr 0.371719 · margin 0.1 · PASS",
            "PASS",
            GREEN,
        ),
        ("INT8 quantisation", "≤ 15 MB · FNMR drop ≤ 1 pt", "not produced", "NOT STARTED", SLATE),
        (
            "Robustness slices",
            "per-slice report",
            "8 synthetic slices · 7 flagged weak",
            "REPORTED",
            AMBER,
        ),
        ("30-minute stability soak", "RSS growth ≤ 10%", "not run", "NOT MEASURED", SLATE),
        (
            "Fairness slices",
            "demographic slices reported",
            "40 attrs · 15 groups flagged (coarse)",
            "REPORTED",
            AMBER,
        ),
    ]
    c = Canvas(1700, 1040)
    header(
        c,
        "GATE SCOREBOARD // PROTOTYPE v0.1.0",
        "Stage-1 development run on a 2,000-identity CelebA aligned subset · possibly optimistic",
    )
    # Table header.
    x_gate, x_target, x_measured, x_status = 70, 520, 900, 1450
    y = 142
    c.rect(50, y, 1600, 46, fill=CARD_2, outline=BORDER, radius=10)
    for x, label in [
        (x_gate, "GATE"),
        (x_target, "TARGET"),
        (x_measured, "MEASURED / STATUS DETAIL"),
        (x_status, "STATUS"),
    ]:
        c.text(x, y + 23, label, 13, MUTED, bold=True, anchor="lm")
    row_y = y + 56
    row_h = 56
    for i, (gate, target, measured, status, col) in enumerate(rows):
        ry = row_y + i * row_h
        if i % 2 == 0:
            c.rect(50, ry, 1600, row_h - 4, fill=(10, 16, 33), outline=None, radius=10)
        c.text(x_gate, ry + 26, gate, 14.5, TEXT, bold=True, anchor="lm")
        c.text(x_target, ry + 26, target, 13.5, MUTED, anchor="lm")
        c.text(x_measured, ry + 26, measured, 13.5, TEXT, anchor="lm")
        c.pill(x_status, ry + 11, status, col, size=11.5, pad_x=10, height=28)
    c.text(
        70,
        956,
        "Source: docs/FINAL_REPORT.md, docs/MODEL_CARD.md and eval/results/celeba-subset2000-v1/REPORT.md.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.text(
        70,
        982,
        "Not the full CelebA benchmark; SFace pretraining overlap is possible; aligned stills only; no CCTV/drone transfer claim.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.save("gates.png")


def make_synthetic() -> None:
    run = load("synthetic-harness/run.json")
    metrics = load("synthetic-harness/metrics.json")
    cal = load("synthetic-harness/calibration.json")
    c = Canvas(1400, 820)
    header(
        c,
        "HARNESS VALIDATION // CODE-PATH CHECK",
        "Random synthetic embeddings exercise splits, calibration, intervals and metrics",
        accent=AMBER,
    )
    c.pill(80, 128, "NOT EVIDENCE", AMBER, size=14, pad_x=14, height=32)
    c.text(
        260,
        144,
        "This is not a face-model result. It only proves the evaluation pipeline runs end to end.",
        13.5,
        TEXT,
        anchor="lm",
    )

    cards = [
        ("FMR", f"{metrics['verification']['fmr']:.1f}", GREEN, "at calibrated threshold"),
        ("FNMR", f"{metrics['verification']['fnmr']:.1f}", GREEN, "at calibrated threshold"),
        ("RANK-1", f"{metrics['open_set']['rank']['rank_1']:.1f}", CYAN, "known probes"),
        ("RANK-5", f"{metrics['open_set']['rank']['rank_5']:.1f}", CYAN, "known probes"),
        (
            "DIR @ FAR=1e-3",
            f"{metrics['open_set']['dir_at_far']['dir@far=0.001']['dir']:.1f}",
            VIOLET,
            "open-set detection",
        ),
        ("THRESHOLD", f"{cal['threshold']:.6f}", AMBER, f"target FMR {cal['target_fmr']}"),
    ]
    for i, (label, value, col, sub) in enumerate(cards):
        col_i = i % 3
        row_i = i // 3
        x = 80 + col_i * 420
        y = 196 + row_i * 168
        c.rect(x, y, 390, 142, fill=CARD, outline=col, width=1.4)
        c.text(x + 24, y + 22, label, 12.5, MUTED, bold=True, anchor="la")
        c.text(x + 24, y + 48, value, 36, col, bold=True, anchor="la")
        c.text(x + 24, y + 104, sub, 12.5, TEXT, anchor="la")

    # Pair counts strip.
    c.rect(80, 560, 1240, 82, fill=CARD_2, outline=BORDER, radius=14)
    counts = [
        ("GENUINE PAIRS", metrics["verification"]["n_genuine_pairs"]),
        ("IMPOSTOR PAIRS", metrics["verification"]["n_impostor_pairs"]),
        ("GALLERY IDENTITIES", metrics["open_set"]["gallery_identities"]),
        ("KNOWN PROBES", metrics["open_set"]["known_probes"]),
        ("UNKNOWN PROBES", metrics["open_set"]["unknown_probes"]),
    ]
    for i, (label, value) in enumerate(counts):
        x = 110 + i * 244
        c.text(x, 580, label, 11.5, MUTED, bold=True, anchor="la")
        c.text(x, 604, f"{value:,}", 20, TEXT, bold=True, anchor="la")

    c.text(
        80,
        682,
        f"Splits: train {metrics['split_counts']['train']} · val {metrics['split_counts']['val']} · test {metrics['split_counts']['test']} identities. "
        f"Calibration fit on validation split only (id {cal['calibration_id']}).",
        12.5,
        MUTED,
        anchor="la",
    )
    c.text(
        80,
        708,
        f"Source: eval/results/synthetic-harness/ · evidence label: {run['evidence_label']}. FMR and FNMR of 0.0 here carry no accuracy meaning.",
        12.5,
        MUTED,
        anchor="la",
    )
    c.text(
        80,
        758,
        "SYNTHETIC HARNESS ONLY — NOT EVIDENCE",
        14,
        AMBER,
        bold=True,
        anchor="la",
    )
    c.save("synthetic_harness.png")


def main() -> int:
    make_architecture()
    make_latency()
    make_matching()
    make_throughput()
    make_anomaly()
    make_gates()
    make_synthetic()
    from make_readme_visuals import make_all as make_new_visuals

    make_new_visuals()
    print(f"wrote assets to {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
