import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import specialists  # noqa: F401
import config
from agent import tools as T

MIN_TOOLS = 8


def test_enough_tools_registered():
    assert len(T.TOOLS) >= MIN_TOOLS


def test_every_tool_has_a_kind_and_schema():
    for name, t in T.TOOLS.items():
        assert t["kind"] in {"read", "analyze", "model", "write", "act", "never"}, name
        assert t["parameters"]["type"] == "object", name


def test_summarize_home_member_runs():
    r = T.call("summarize_member", {"member": config.HOME_MEMBER})
    assert r["rows"] > 0 and 0 <= r["outcome_rate"] <= 1


def test_model_card_facts_available():
    r = T.call("model_card_facts", {})
    assert "neutral_test_accuracy" in r and r["gate_decision"] == "PASS"


def test_prescriptive_secondary_action_runs():
    import coordinator as C
    from agent import loop, policy as P
    from agent import tools as T
    rec = T.call("recommend_action", {"member": "Lakeshore General", "record_id": "LG-02374"})
    assert rec["secondary_action"] == "flag_chart_for_pharmacist"
    pol = P.load_policy()
    q = "Whom should the nurses call first at Lakeshore General? Month 11."
    history = loop.run_task(q, C.make_planner("scripted", pol), pol, approve="auto", quiet=True)
    ran = [h["tool"] for h in history if h["status"] in ("allowed", "approved")]
    assert "flag_chart_for_pharmacist" in ran
    assert ran.index("flag_chart_for_pharmacist") > ran.index(rec["recommended_action"])


def test_small_months_are_suppressed():
    r = T.call("trend_by_month", {"member": "Pinecrest Rural"})
    assert 8 not in r["rate_by_month"] and 8 in r["suppressed_months"]
    assert "error" in T.call("month_over_month", {"member": "Pinecrest Rural", "month": 8})