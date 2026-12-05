"""Two independent implementations agree; a recorded file equals a live tail; a seed reproduces."""

import subprocess
import sys

from helpers import clean_run, make_run  # noqa: F401  (clean_run is a fixture)

import verify
from obs import metrics
from obs.events import Tail


def test_standalone_recompute_equals_dashboard_metrics_on_a_clean_run(clean_run):
    path, events = clean_run
    assert verify.headline(verify.load(path)) == metrics.headline(events)


def test_standalone_recompute_equals_dashboard_metrics_on_a_faulty_run(tmp_path):
    path = tmp_path / "faulty.jsonl"
    events = make_run(path, fault="dup_decision")
    assert verify.headline(verify.load(str(path))) == metrics.headline(events)


def test_verify_shares_no_code_with_obs():
    lines = open(verify.__file__).read().splitlines()
    assert not [line for line in lines if line.lstrip().startswith(("import obs", "from obs"))]


def test_live_tail_and_recorded_file_give_identical_metrics(clean_run, tmp_path):
    path, events = clean_run
    data = open(path, "rb").read()
    live = str(tmp_path / "live.jsonl")
    tail, seen = Tail(live), []
    with open(live, "wb") as fh:
        for i in range(0, len(data), 4099):
            fh.write(data[i : i + 4099])
            fh.flush()
            seen += tail.poll()
    assert metrics.headline(seen) == metrics.headline(events)


def test_same_seed_reproduces_every_count_and_decision(clean_run, tmp_path):
    _, first = clean_run
    again = make_run(tmp_path / "again.jsonl")
    a, b = metrics.headline(first), metrics.headline(again)
    assert metrics.deterministic(a) == metrics.deterministic(b)
    assert a["confusion"]["tp"] > 0 and a["ttd"]["detected"] > 0  # not vacuously equal


def test_different_seed_gives_different_numbers(clean_run, tmp_path):
    _, first = clean_run
    other = make_run(tmp_path / "other.jsonl", seed=8)
    assert metrics.deterministic(metrics.headline(first)) != metrics.deterministic(metrics.headline(other))


def test_cli_exits_zero_on_matching_replay_and_one_on_mismatch(clean_run, tmp_path):
    path, _ = clean_run
    make_run(tmp_path / "same.jsonl")
    make_run(tmp_path / "diff.jsonl", seed=8)

    def cli(other):
        cmd = [sys.executable, verify.__file__, path, str(tmp_path / other)]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    same, diff = cli("same.jsonl"), cli("diff.jsonl")
    assert same.returncode == 0 and "REPLAY OK" in same.stdout
    assert diff.returncode == 1 and "REPLAY MISMATCH" in diff.stdout
