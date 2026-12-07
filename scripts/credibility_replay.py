import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("original", "jpeg95", "jpeg75", "resize075")


def main():
    output = ROOT / "research/credibility_replay.json"
    if output.exists():
        raise FileExistsError(output)
    plan = [(f"B01_npr_base_s{seed}", CONDITIONS) for seed in (17, 29, 43)]
    plan += [(f"B01_npr_base_random_s{seed}", CONDITIONS) for seed in (17, 29, 43)]
    plan += [(f"B01_npr_base_matched_s{seed}", ("original",)) for seed in (17, 29, 43)]
    evidence = []
    for run_id, conditions in plan:
        directory = ROOT / "analysis/evaluations" / run_id
        existing = [(directory / condition / "summary.json").exists() for condition in conditions]
        if any(existing) and not all(existing):
            raise RuntimeError(f"Partial prior evaluation: {run_id}; preserve and investigate")
        if not all(existing):
            command = [sys.executable, "-X", "utf8", "scripts/evaluate_dev.py", "--run-id", run_id,
                       "--conditions", *conditions, "--device", "cuda", "--num-workers", "2"]
            subprocess.run(command, cwd=ROOT, check=True)
        for condition in conditions:
            summary = json.loads((directory / condition / "summary.json").read_text(encoding="utf-8"))
            if summary["device"] != "cuda" or summary["precision_diagnostic"] or summary["metrics"]["images"] != 1200:
                raise ValueError(f"Wrong evaluation scope: {run_id}/{condition}")
            if condition == "original" and not summary["integrity_passed"]:
                raise ValueError(f"Replay failed: {run_id}")
            evidence.append({"run_id": run_id, "condition": condition, "reused": all(existing),
                             "metrics": summary["metrics"], "checkpoint_sha256": summary["checkpoint_sha256"],
                             "summary": str((directory / condition / "summary.json").relative_to(ROOT)),
                             "integrity_passed": summary.get("integrity_passed")})
        print(json.dumps({"completed_run": run_id, "conditions": conditions}), flush=True)
    report = {"finished_at": datetime.now(timezone.utc).isoformat(), "runs": len(plan), "evaluations": evidence,
              "scope": "fixed dev1200; no training; audit/test remain sealed; seed17 original baseline reused"}
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
