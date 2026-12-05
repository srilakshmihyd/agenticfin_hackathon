from agentcircuit.contracts import Evidence, EvidenceSource, EvidenceStatus
from agentcircuit.shared import memory
from agentcircuit.shared.memory import SharedMemory, dataset_for
import pytest

from conftest import RUN, open_accounts, pay


class FakeBackend:
    def __init__(self):
        self.writes = {}

    async def write(self, dataset, texts):
        self.writes.setdefault(dataset, []).extend(texts)

    async def search(self, dataset, query, top_k):
        return [t for t in self.writes.get(dataset, []) if query in t][:top_k]


@pytest.fixture
def mem():
    m = SharedMemory(FakeBackend())
    memory.install(m)
    yield m
    memory.install(None)


def test_every_change_is_written_to_memory(service, admin, clock, mem):
    open_accounts(service, admin, ["a", "b"])
    d = pay(service, clock, "a", "b", 1_000)
    assert mem.flush(10)
    texts = mem.backend.writes[dataset_for(RUN)]
    assert any("risk.decision" in t and d.payment_id in t for t in texts)
    assert any("ledger.transfer" in t for t in texts)
    assert mem.status()["failed"] == 0


def test_memory_search_tool_is_scoped_and_unverified(service, repo, admin, clock, mem):
    from agentcircuit.risk_payment.tools.registry import ToolContext, ToolRegistry

    open_accounts(service, admin, ["a", "b"])
    d = pay(service, clock, "a", "b", 1_000)
    mem.flush(10)
    ctx = ToolContext(repository=repo, run_id=RUN, investigation_id="inv-1", payment_id="", now=clock())
    out = ToolRegistry.load().call(ctx, "memory_search", {"query": d.payment_id}, mode="live")
    assert out["result"]["results"]
    ev = out["evidence"][0]
    assert ev["source"] == "MEMORY" and ev["status"] == "UNVERIFIED"
    other = ToolContext(repository=repo, run_id="other-run", investigation_id="inv-2", payment_id="", now=clock())
    assert ToolRegistry.load().call(other, "memory_search", {"query": d.payment_id}, mode="live")["result"]["results"] == []


def test_memory_evidence_can_never_be_verified():
    with pytest.raises(ValueError):
        Evidence(run_id=RUN, evidence_id="ev-x", source=EvidenceSource.MEMORY, status=EvidenceStatus.VERIFIED,
                 tool="memory_search", summary="s", issued_at="2026-12-05T12:00:00Z")


def test_failing_memory_never_breaks_payments(service, admin, clock):
    class Broken(FakeBackend):
        async def write(self, dataset, texts):
            raise RuntimeError("down")

    m = SharedMemory(Broken())
    memory.install(m)
    try:
        open_accounts(service, admin, ["a", "b"])
        assert pay(service, clock, "a", "b", 1_000).decision.value == "APPROVED"
        m.flush(10)
        assert m.status()["failed"] > 0
    finally:
        memory.install(None)


def test_ui_memory_search_needs_admin_token(monkeypatch):
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("ui", pathlib.Path(__file__).parents[1] / "scripts" / "ui.py")
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    monkeypatch.setenv("AGENTCIRCUIT_ADMIN_TOKEN", "t0k")
    assert ui.admin_ok("") == (False, "wrong admin token")
    assert ui.admin_ok("t0k") == (True, "")
    monkeypatch.delenv("AGENTCIRCUIT_ADMIN_TOKEN")
    assert ui.admin_ok("anything")[0] is False
    assert ui.do_memory_search(None, {"query": ""})["ok"] is False


def test_code_panel_serves_only_the_allow_list():
    import importlib.util, pathlib
    spec = importlib.util.spec_from_file_location("ui2", pathlib.Path(__file__).parents[1] / "scripts" / "ui.py")
    ui = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ui)
    assert "DSPy investigator" in ui.build_code("")["files"]
    ok = ui.build_code("DSPy investigator")
    assert ok["path"].endswith("dspy_investigator.py") and "class DSPyInvestigator" in ok["code"]
    for bad in ("../../.env", ".env", "agentcircuit/risk_payment/dspy_investigator.py", "nope"):
        assert ui.build_code(bad) == {"error": "unknown file"}
    assert not any(".env" in p for p in ui.CODE_FILES.values())
