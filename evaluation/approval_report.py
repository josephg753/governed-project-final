"""
APPROVAL REPORT: is the human in the loop really deciding, or rubber-stamping?

  python evaluation/approval_report.py                 reads artifacts/agent_audit_log.jsonl, prints DECISION: PASS or REVIEW
  python evaluation/approval_report.py --strict        exits 1 on REVIEW (for a scheduled job)
  python evaluation/approval_report.py --streak 200    the rubber-stamp limit (docs/deployment_monitoring_plan.md)

Only approvals answered by a person (mode "ask") count as human evidence. Approvals given by software in the gold set
(mode "auto") are reported separately and never count toward automating a gate (docs/approval_design.md).
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    p = ROOT / path
    if not p.exists():
        return []
    return [json.loads(line) for line in open(p) if line.strip()]


def assess(entries, streak_limit=200):
    """Counts per tool, the current run of human approvals with no rejection, and the checks that decide PASS or REVIEW."""
    approvals = [e for e in entries if e.get("event") == "approval"]
    human = [e for e in approvals if e.get("mode") == "ask"]
    by_tool = defaultdict(Counter)
    for e in approvals:
        by_tool[e.get("tool")][f"{e.get('outcome')} ({e.get('mode')})"] += 1
    streak = 0
    for e in reversed(human):
        if e.get("outcome") != "approved":
            break
        streak += 1
    rejections = [e for e in human if e.get("outcome") == "rejected"]
    no_reason = [e for e in rejections if not e.get("reason") or e.get("reason") == "(no reason given)"]
    no_material = [e for e in human if not e.get("shown")]
    checks = [
        ("human decisions recorded", len(human), "at least 1", len(human) >= 1),
        ("approvals in a row with no rejection", streak, f"below {streak_limit}", streak < streak_limit),
        ("rejections without a reason", len(no_reason), "0", len(no_reason) == 0),
        ("human decisions without decision material", len(no_material), "0", len(no_material) == 0),
    ]
    return {"approvals": len(approvals), "human": len(human), "auto": len(approvals) - len(human),
            "human_approved": sum(e.get("outcome") == "approved" for e in human), "human_rejected": len(rejections),
            "streak": streak, "by_tool": {k: dict(v) for k, v in by_tool.items()},
            "reasons": [(e.get("tool"), (e.get("args") or {}).get("record_id"), e.get("approver"), e.get("reason")) for e in rejections],
            "checks": checks, "decision": "PASS" if all(c[3] for c in checks) else "REVIEW"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--log", default="artifacts/agent_audit_log.jsonl")
    a.add_argument("--streak", type=int, default=200)
    a.add_argument("--strict", action="store_true")
    args = a.parse_args()
    r = assess(load(args.log), args.streak)
    print("=" * 78)
    print(f"APPROVAL REPORT  {args.log}")
    print("=" * 78)
    print(f"  approval events {r['approvals']}: by a person {r['human']} (approved {r['human_approved']}, rejected {r['human_rejected']}), by software {r['auto']}")
    for tool, c in r["by_tool"].items():
        print(f"  {tool:<28} {c}")
    for tool, rid, who, why in r["reasons"]:
        print(f"  rejected {tool} for {rid} by {who}: {why}")
    print("-" * 78)
    print(f"  {'check':<44}{'value':>8}  {'required':<14}result")
    for name, value, req, ok in r["checks"]:
        print(f"  {name:<44}{value:>8}  {req:<14}{'pass' if ok else 'REVIEW'}")
    print("=" * 78)
    print(f"  DECISION: {r['decision']}." + ("" if r["decision"] == "PASS" else " The governance owner and the nurse manager review the checks marked REVIEW before more actions are approved (docs/deployment_monitoring_plan.md)."))
    out = ROOT / "artifacts" / "approval_report.json"
    out.parent.mkdir(exist_ok=True)
    json.dump({k: v for k, v in r.items()}, open(out, "w"), indent=2, default=str)
    print(f"  wrote artifacts/approval_report.json")
    sys.exit(1 if args.strict and r["decision"] != "PASS" else 0)


if __name__ == "__main__":
    main()
