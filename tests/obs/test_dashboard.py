"""The pages themselves: green on a clean run, red on a faulty one, and identical for live and recorded."""

import shutil

import pytest
from helpers import clean_run, make_run  # noqa: F401  (clean_run is a fixture)
from streamlit.testing.v1 import AppTest


def open_dashboard(runs_dir, monkeypatch, page="together"):
    """One page of the dashboard. The checks banner and the full trace picker are on "together"."""
    monkeypatch.setenv("OBS_RUNS_DIR", str(runs_dir))
    at = AppTest.from_file("../../dashboard.py", default_timeout=30)
    at.query_params["page"] = page
    return at.run()


def rendered(at):
    """Everything the page shows, minus the caption that names the file."""
    tables = [df.value.to_json() for df in at.dataframe]  # JSON, because NaN != NaN in a dict compare
    return tables, [m.value for m in at.markdown], [m.value for m in at.metric], [e.value for e in at.error]


def test_clean_run_renders_green_with_no_exception(clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    at = open_dashboard(tmp_path, monkeypatch)
    assert not at.exception and not at.error
    assert at.success[0].value == "All 7 checks pass"


@pytest.mark.parametrize("fault", ["dup_decision", "leak_money", "approve_after_freeze"])
def test_fault_injected_run_renders_red(fault, tmp_path, monkeypatch):
    make_run(tmp_path / "run.jsonl", fault=fault)
    at = open_dashboard(tmp_path, monkeypatch)
    assert not at.exception
    assert "FAIL" in at.error[0].value


def test_live_run_shown_in_two_halves_ends_identical_to_the_recorded_file(clean_run, tmp_path, monkeypatch):
    data = open(clean_run[0], "rb").read()
    live_dir, rec_dir = tmp_path / "live", tmp_path / "rec"
    live_dir.mkdir(), rec_dir.mkdir()
    half = len(data) // 2  # lands mid-line: the tail must hold the partial line back
    (live_dir / "run.jsonl").write_bytes(data[:half])
    live = open_dashboard(live_dir, monkeypatch)
    assert live.warning and "Pending" in live.warning[0].value and not live.error
    with open(live_dir / "run.jsonl", "ab") as fh:
        fh.write(data[half:])
    live.run()
    (rec_dir / "run.jsonl").write_bytes(data)
    recorded = open_dashboard(rec_dir, monkeypatch)
    assert rendered(live) == rendered(recorded)
    assert recorded.success


def test_picking_a_frozen_agent_shows_the_rule_the_cycle_and_the_trace(clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    at = open_dashboard(tmp_path, monkeypatch)
    at.selectbox(key="group").select("Frozen agents").run()
    text = " ".join(m.value for m in at.markdown)
    assert "Rule that fired: `cycle`" in text and "Flagged cycle" in text


def test_picking_a_retried_dispute_shows_both_qwen_exchanges_and_the_validation(clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    at = open_dashboard(tmp_path, monkeypatch, "disputes")
    retried = next(o for o in at.selectbox(key="dispute_pick").options if "retried" in o)
    at.selectbox(key="dispute_pick").select(retried).run()
    assert len(at.expander) == 2 and len(at.json) == 4
    assert "invalid" in at.warning[0].value and "Dispute outcome" in " ".join(m.value for m in at.markdown)


@pytest.mark.parametrize("page", ["town", "risk", "disputes", "together", "debug"])
def test_every_page_renders_a_run_that_has_no_simulator_directory(page, clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    at = open_dashboard(tmp_path, monkeypatch, page)
    assert not at.exception and not at.error
    if page == "town":
        assert "no simulator log" in at.info[0].value


def test_the_page_that_opens_is_the_safety_layer_and_an_unknown_page_name_falls_back_to_it(clean_run, tmp_path, monkeypatch):
    shutil.copy(clean_run[0], tmp_path / "run.jsonl")
    monkeypatch.setenv("OBS_RUNS_DIR", str(tmp_path))
    plain = AppTest.from_file("../../dashboard.py", default_timeout=30).run()
    assert "**The safety layer between agents that pay each other.**" in plain.markdown[0].value
    assert "**The safety layer" in open_dashboard(tmp_path, monkeypatch, "nope").markdown[0].value
    assert "**Town simulator" in open_dashboard(tmp_path, monkeypatch, "town").markdown[0].value
