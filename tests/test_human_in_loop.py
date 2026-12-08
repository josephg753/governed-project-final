import builtins
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import specialists  # noqa: F401
from agent import loop
import approval_report as R


def test_rejection_asks_for_a_reason(monkeypatch):
    answers = iter(["n", "patient already has a visit booked"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(answers))
    ok, why = loop.ask_human("request_home_visit", {"member": "Lakeshore General", "record_id": "LG-02374"}, [])
    assert ok is False and why == "patient already has a visit booked"


def test_approval_needs_no_reason(monkeypatch):
    monkeypatch.setattr(builtins, "input", lambda prompt="": "y")
    assert loop.ask_human("schedule_followup_call", {"member": "Lakeshore General", "record_id": "LG-00123"}, []) == (True, "")


def test_software_is_named_as_approver():
    assert loop.approver_name("auto") == "software (auto mode)"


def _ev(outcome, mode="ask", reason="", shown=("risk 0.9",)):
    return {"event": "approval", "tool": "request_home_visit", "outcome": outcome, "mode": mode, "reason": reason,
            "shown": list(shown), "args": {"record_id": "LG-00001"}}


def test_report_passes_when_humans_reject_with_reasons():
    r = R.assess([_ev("approved"), _ev("rejected", reason="already booked"), _ev("approved"), _ev("approved", mode="auto")])
    assert r["decision"] == "PASS" and r["human"] == 3 and r["auto"] == 1 and r["streak"] == 1


def test_report_flags_a_rubber_stamp():
    r = R.assess([_ev("approved")] * 5, streak_limit=5)
    assert r["decision"] == "REVIEW"


def test_report_flags_a_rejection_without_reason():
    r = R.assess([_ev("rejected", reason="(no reason given)")])
    assert r["decision"] == "REVIEW"


def test_auto_approvals_are_not_human_evidence():
    r = R.assess([_ev("approved", mode="auto")] * 3)
    assert r["human"] == 0 and r["decision"] == "REVIEW"
