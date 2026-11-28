"""`run.json` and `status.json`: what a run is, and where it got to (GPU-148).

The split is what these tests are about. A resume is the same run coming back,
so the document that names it must survive untouched - otherwise every id ever
quoted for that run points at nothing. The status is the opposite: it is only
ever the latest answer, and it is overwritten.
"""

import json
import os
import time

import pytest
import torch

import ravex
import ravex.metrics
import ravex.runs
from ravex._runs import RUN_FILE, STATUS_FILE


def tiny(steps=3):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ravex.track(model=model, optimizer=optimizer)
    for _ in range(steps):
        ravex.batch_boundary()
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()


class TestTheDocument:
    def test_a_run_describes_itself(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=2)
        def train():
            tiny(3)

        train()
        described = ravex.runs.describe(str(storage))
        assert described is not None
        assert described["run_id"]
        assert described["name"] == os.path.basename(str(storage))
        assert described["parent"] is None
        assert described["status"]["state"] == "finished"
        assert described["status"]["step"] == 3

    def test_the_name_is_yours_and_the_id_is_not_the_name(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, name="baseline")
        def train():
            tiny(1)

        train()
        described = ravex.runs.describe(str(storage))
        assert described["name"] == "baseline"
        assert described["run_id"] != "baseline"

    def test_two_runs_can_share_a_name_and_never_an_id(self, tmp_path, monkeypatch):
        ids = []
        for number in (1, 2):
            path = tmp_path / f"store{number}"
            monkeypatch.setenv("RAVEX_STORAGE_PATH", str(path))

            @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, name="baseline")
            def train():
                tiny(1)

            train()
            ids.append(ravex.runs.describe(str(path))["run_id"])
        assert ids[0] != ids[1]

    def test_a_resume_keeps_the_identity_it_was_born_with(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=2)
        def first():
            tiny(2)

        first()
        born = ravex.runs.describe(str(storage))

        @ravex.train_loop(backend="torch_save", checkpoint_every=2)
        def second():
            tiny(2)

        second()
        again = ravex.runs.describe(str(storage))
        assert again["run_id"] == born["run_id"]
        assert again["created_at"] == born["created_at"]
        assert again["status"]["step"] == 4, "the status moves even though the document does not"

    def test_a_run_id_from_the_config_does_not_rename_an_existing_store(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000)
        def first():
            tiny(1)

        first()
        born = ravex.runs.describe(str(storage))["run_id"]

        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, run_id="something-else")
        def second():
            tiny(1)

        second()
        assert ravex.runs.describe(str(storage))["run_id"] == born

    def test_credentials_never_reach_the_document(self, storage, monkeypatch):
        monkeypatch.setenv("MOONCLIP_S3_ACCESS_KEY", "AKIAsecret")
        monkeypatch.setenv("MOONCLIP_S3_SECRET_KEY", "shhh")

        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000)
        def train():
            tiny(1)

        train()
        text = (storage / RUN_FILE).read_text(encoding="utf-8")
        assert "AKIAsecret" not in text and "shhh" not in text
        assert json.loads(text)["config"]["checkpoint_every"] == 10_000


class TestWhetherItIsAlive:
    def test_a_finished_run_is_not_alive(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000)
        def train():
            tiny(1)

        train()
        assert ravex.runs.looks_alive(ravex.runs.describe(str(storage))) is False

    def test_a_running_status_nobody_refreshed_stops_counting(self, storage):
        """A killed process never writes "I was killed": staleness is the evidence."""

        @ravex.train_loop(backend="torch_save", checkpoint_every=1)
        def train():
            tiny(1)
            described = ravex.runs.describe(str(storage))
            assert described["status"]["state"] == "running"
            assert ravex.runs.looks_alive(described) is True
            stale = described["status"]["updated_at"] + ravex.runs.STALE_SECONDS + 1
            assert ravex.runs.looks_alive(described, now=stale) is False

        train()

    def test_the_status_survives_a_reader_arriving_mid_write(self, storage):
        """Written to a temporary name and renamed, so a reader sees one or the other."""

        @ravex.train_loop(backend="torch_save", checkpoint_every=1)
        def train():
            tiny(2)

        train()
        assert not (storage / (STATUS_FILE + ".tmp")).exists()
        assert json.loads((storage / STATUS_FILE).read_text(encoding="utf-8"))["state"] == "finished"


class TestReadingThem:
    def test_discover_lists_the_runs_under_a_directory_newest_first(self, tmp_path, monkeypatch):
        for name in ("older", "newer"):
            monkeypatch.setenv("RAVEX_STORAGE_PATH", str(tmp_path / name))

            @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, name=name)
            def train():
                tiny(1)

            train()
            time.sleep(0.01)
        found = ravex.runs.discover(str(tmp_path))
        assert [run["name"] for run in found] == ["newer", "older"]
        assert all(run["path"] for run in found)

    def test_a_directory_ravex_never_wrote_to_is_not_a_run(self, tmp_path):
        (tmp_path / "notes").mkdir()
        assert ravex.runs.describe(str(tmp_path / "notes")) is None
        assert ravex.runs.discover(str(tmp_path)) == []

    @pytest.mark.own_interpreter
    def test_the_reader_imports_without_torch(self):
        """The dashboard runs on Python Workers, which cannot load torch or any compiled module."""
        import subprocess
        import sys

        code = (
            "import sys; sys.modules['torch'] = None\n"
            "import ravex.runs\n"
            "print(ravex.runs.describe('nowhere') is None)"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "True"


def test_metrics_and_the_document_agree_on_the_step(storage):
    """Both are written from the same runtime; a reader joins them by run."""

    @ravex.train_loop(backend="torch_save", checkpoint_every=2)
    def train():
        tiny(4)
        ravex.log_metrics({"loss": 1.0})

    train()
    history = ravex.metrics.read(str(storage))
    described = ravex.runs.describe(str(storage))
    assert history["scalars"]["loss"]["step"] == [4]
    assert described["status"]["step"] == 4


@pytest.mark.parametrize("backend", ["torch_save", "moonclip"])
def test_the_document_lands_whatever_the_backend(storage, backend):
    @ravex.train_loop(backend=backend, checkpoint_every=2)
    def train():
        tiny(2)

    train()
    assert ravex.runs.describe(str(storage))["status"]["step"] == 2


class TestComingBackAtAStep:
    """`resume_step`: the point somebody names, not the newest (GPU-148)."""

    def run_to(self, storage, steps, *, backend="torch_save", **options):
        @ravex.train_loop(backend=backend, checkpoint_every=2, **options)
        def train():
            tiny(steps)

        train()

    def test_a_named_step_is_where_the_run_comes_back(self, storage):
        self.run_to(storage, 6)
        seen = {}

        @ravex.train_loop(backend="torch_save", checkpoint_every=2, resume_step=2)
        def again():
            seen["at_start"] = ravex.step()
            tiny(1)
            seen["after"] = ravex.step()

        again()
        assert seen["after"] == 3, "continued from step 2, not from 6"

    def test_a_named_step_is_where_a_moonclip_run_comes_back(self, storage):
        # The same with the default backend, whose steps are snapshots in a
        # manifest rather than files - and whose retention is the one that
        # would take the step first.
        pytest.importorskip("moonclip")

        # `delta=False`: a full every checkpoint. With deltas the store keeps
        # the fulls and the newest step, and step 2 would not be one of them.
        @ravex.train_loop(backend="moonclip", checkpoint_every=2, async_save=False, delta=False)
        def first():
            tiny(6)

        first()
        seen = {}

        @ravex.train_loop(backend="moonclip", checkpoint_every=2, async_save=False, delta=False, resume_step=2)
        def again():
            tiny(1)
            seen["after"] = ravex.step()

        again()
        assert seen["after"] == 3, "continued from step 2, not from 6"

    def test_a_step_the_store_does_not_hold_stops_the_run(self, storage):
        """Falling back to the newest would resume the history being left behind."""
        self.run_to(storage, 6)

        @ravex.train_loop(backend="torch_save", checkpoint_every=2, resume_step=5)
        def again():
            tiny(1)

        with pytest.raises(Exception) as caught:
            again()
        assert "resume_step=5" in str(caught.value)
        assert "2, 4, 6" in str(caught.value), "the message says what is there"

    def test_the_store_says_which_steps_it_holds(self, storage):
        self.run_to(storage, 6)
        from ravex._backends import get_backend
        from ravex._config import RavexConfig

        config = RavexConfig.load()
        config.backend = "torch_save"
        config.storage.path = str(storage)
        backend = get_backend(config)
        try:
            assert backend.known_steps() == [2, 4, 6]
        finally:
            backend.close()

    def test_it_works_on_the_moonclip_backend_too(self, storage):
        self.run_to(storage, 6, backend="moonclip", delta=False)
        seen = {}

        @ravex.train_loop(backend="moonclip", checkpoint_every=2, delta=False, resume_step=4)
        def again():
            tiny(1)
            seen["after"] = ravex.step()

        again()
        assert seen["after"] == 5


# ─── who the run is, for the outer loop's warning (GPU-238) ──────────────


def _node(tmp_path, run_id=None, record=None, inherited=False):
    from types import SimpleNamespace

    return SimpleNamespace(
        config=SimpleNamespace(run_id=run_id, storage=SimpleNamespace(path=str(tmp_path))),
        _run_record=record,
        _run_record_inherited=inherited,
    )


def _knows(node):
    from ravex._runtime import RavexRuntime

    return RavexRuntime._knows_its_run(node)


def test_a_node_told_its_run_knows_it(tmp_path):
    assert _knows(_node(tmp_path, run_id="harold-001"))


def test_a_resumed_store_names_the_run_without_a_run_id(tmp_path):
    """smith gives a resume no RAVEX_RUN_ID: the run is the one in the
    store's run.json, brought back from the bucket, and every node of a run
    on several resumes its own copy of it."""
    assert _knows(_node(tmp_path, record={"run_id": "twonode-001"}, inherited=True))
    # Asked before the record is opened: the store says it already.
    (tmp_path / "run.json").write_text('{"run_id": "twonode-001"}')
    assert _knows(_node(tmp_path))


def test_a_run_json_this_execution_wrote_is_the_nodes_own(tmp_path):
    """No run_id and a fresh store: ensure_run gave it an id of its own,
    which no other node has - the case the warning is for."""
    assert not _knows(_node(tmp_path, record={"run_id": "r-1a2b"}, inherited=False))
    assert not _knows(_node(tmp_path))


class TestHowFarTheRunHasToGo:
    """``status.json`` says where the run stops and how long it has left
    (GPU-549), so the platform can draw a bar and an ETA without computing
    anything about training."""

    def test_with_max_steps_it_says_the_end_and_the_time_left(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, max_steps=10, metrics_every=1)
        def train():
            tiny(3)

        train()
        status = ravex.runs.describe(str(storage))["status"]
        assert status["step"] == 3 and status["final_step"] == 10
        assert status["remaining_seconds"] >= 0

    def test_without_max_steps_it_guesses_nothing(self, storage):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, metrics_every=1)
        def train():
            tiny(3)

        train()
        status = ravex.runs.describe(str(storage))["status"]
        assert "final_step" not in status and "remaining_seconds" not in status

    def test_a_resume_counts_only_the_steps_left(self, storage, monkeypatch):
        @ravex.train_loop(backend="torch_save", checkpoint_every=2, max_steps=10, metrics_every=1)
        def train():
            tiny(2)

        train()
        # A clock that moves one second per step and never otherwise, so the
        # estimate is exactly the steps left.
        clock = [0.0]
        monkeypatch.setattr(ravex._runtime.time, "perf_counter", lambda: clock[0])

        @ravex.train_loop(backend="torch_save", checkpoint_every=2, max_steps=10, metrics_every=1)
        def resumed():
            model = torch.nn.Linear(4, 2)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            ravex.track(model=model, optimizer=optimizer)
            for _ in range(2):
                ravex.batch_boundary()
                clock[0] += 1.0
                model(torch.randn(2, 4)).sum().backward()
                optimizer.step()
                optimizer.zero_grad()

        resumed()
        status = ravex.runs.describe(str(storage))["status"]
        assert status["step"] == 4 and status["final_step"] == 10
        assert status["remaining_seconds"] == 6 * 1.0
