"""Run the synthetic multi-source anomaly scenario and write metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from idem.evaluation.report import write_run_bundle  # noqa: E402
from idem.evaluation.scenarios import generate_scenario, run_scenario  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="eval/results/scenarios")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    scenario = generate_scenario(seed=args.seed)
    result = run_scenario(scenario)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenario.json").write_text(json.dumps(scenario.to_dict(), indent=2), encoding="utf-8")
    write_run_bundle(
        out,
        run_info={"scenario": scenario.name, "seed": args.seed},
        metrics=result["metrics"],
        not_evidence=False,
    )
    print(json.dumps(result["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
