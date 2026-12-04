"""A fork from a parent that lives in a bucket (GPU-159).

On a platform of rented machines the parent was written somewhere else: its
store is a prefix in the bucket, and a fork on a new machine names it by the
``store_uri`` the parent reported - ``s3://bucket/prefix``. The copy comes down,
the step is read from it, and the copy goes away.

The address parsing is tested everywhere; the fork itself needs an S3 endpoint
and skips without one, with the same setup as ``tests/unit/test_metrics_s3.py``::

    RAVEX_TEST_S3_ENDPOINT=http://127.0.0.1:9000 pytest tests/unit/test_fork_s3.py
"""

import os
import uuid

import pytest
import torch

import ravex
import ravex.runs
from ravex._resume import ResumeStepMissing
from ravex._runtime import _bucket_uri, _staging_root

ENDPOINT = os.environ.get("RAVEX_TEST_S3_ENDPOINT")
BUCKET = os.environ.get("RAVEX_TEST_S3_BUCKET", "ravex-test")
ACCESS = os.environ.get("RAVEX_TEST_S3_ACCESS_KEY", "minioadmin")
SECRET = os.environ.get("RAVEX_TEST_S3_SECRET_KEY", "minioadmin")

needs_s3 = pytest.mark.skipif(
    not ENDPOINT, reason="RAVEX_TEST_S3_ENDPOINT is not set; no S3 endpoint to test against"
)


class TestTheAddress:
    def test_a_path_is_not_a_bucket(self, tmp_path):
        assert _bucket_uri(str(tmp_path)) is None
        assert _bucket_uri("runs/harold-001") is None

    def test_bucket_and_prefix(self):
        assert _bucket_uri("s3://gpuzero/runs/harold-001") == ("gpuzero", "runs/harold-001")
        assert _bucket_uri("s3://gpuzero/runs/harold-001/") == ("gpuzero", "runs/harold-001")
        assert _bucket_uri("s3://gpuzero") == ("gpuzero", "")

    def test_no_bucket_is_refused(self):
        with pytest.raises(ValueError):
            _bucket_uri("s3:///runs/harold-001")


class TestWhereTheParentComesDown:
    """GPU-577: on a node the training runs as a user that owns its store and
    not the folder the stores are in, and the copy that was made beside the
    store failed there with EACCES - an error the probe thread swallowed."""

    def test_beside_the_store_when_that_folder_can_be_written(self, tmp_path):
        assert _staging_root(str(tmp_path / "child")) == str(tmp_path)

    def test_the_temporary_folder_when_it_cannot(self, tmp_path, monkeypatch):
        writable = os.access
        monkeypatch.setattr(os, "access", lambda path, mode: path != str(tmp_path) and writable(path, mode))
        assert _staging_root(str(tmp_path / "child")) is None


def train_to(total, lr=0.1, seen=None):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    ravex.track(model=model, optimizer=optimizer)
    while ravex.step() < total:
        ravex.batch_boundary()
        model(torch.randn(2, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad()
        if seen is not None and "start" not in seen:
            seen["start"] = ravex.step() - 1
    return model


def in_bucket(monkeypatch, path, prefix):
    monkeypatch.setenv("RAVEX_STORAGE_TYPE", "s3")
    monkeypatch.setenv("RAVEX_STORAGE_PATH", str(path))
    monkeypatch.setenv("RAVEX_STORAGE_BUCKET", BUCKET)
    monkeypatch.setenv("RAVEX_STORAGE_PREFIX", prefix)
    monkeypatch.setenv("RAVEX_STORAGE_ENDPOINT", ENDPOINT or "")
    monkeypatch.setenv("RAVEX_STORAGE_PATH_STYLE", "true")
    monkeypatch.setenv("MOONCLIP_S3_ACCESS_KEY", ACCESS)
    monkeypatch.setenv("MOONCLIP_S3_SECRET_KEY", SECRET)


@needs_s3
class TestForkFromABucket:
    def test_a_fork_on_another_machine_starts_from_the_parents_step(self, tmp_path, monkeypatch):
        pytest.importorskip("moonclip")
        base = "fork-test-" + uuid.uuid4().hex[:8]
        # The parent, on "one machine": a staging directory that is deleted
        # afterwards, so the only copy left is the bucket's.
        parent_dir = tmp_path / "machine-a" / "base"
        in_bucket(monkeypatch, parent_dir, base + "/base")
        # `delta=False`: a full every checkpoint, so step 4 is still there to
        # fork from. With deltas the store keeps a window of the last
        # `checkpoint_every` steps, and step 4 slides out of it (GPU-209).
        ravex.train_loop(
            backend="moonclip", checkpoint_every=2, async_save=False, delta=False, name="base"
        )(lambda: train_to(6))()
        parent_id = ravex.runs.describe(str(parent_dir))["run_id"]
        import shutil

        shutil.rmtree(tmp_path / "machine-a")

        # The fork, on "another": nothing of the parent on its disk.
        child_dir = tmp_path / "machine-b" / "child"
        in_bucket(monkeypatch, child_dir, base + "/child")
        seen = {}
        ravex.train_loop(
            backend="moonclip",
            checkpoint_every=2,
            async_save=False,
            delta=False,
            fork_from="s3://%s/%s/base" % (BUCKET, base),
            fork_step=4,
        )(lambda: train_to(8, seen=seen))()

        assert seen["start"] == 4
        described = ravex.runs.describe(str(child_dir))
        assert described["parent"] == {"run": parent_id, "step": 4}
        assert described["status"]["state"] == "finished"
        # The copy of the parent went away with the fork's start.
        assert [n for n in os.listdir(tmp_path / "machine-b") if n.startswith(".fork-parent-")] == []

    def test_a_fork_from_a_step_inside_the_delta_window(self, tmp_path, monkeypatch):
        """With a delta per step the restore brings down the newest snapshot
        and its base; a step in between is fetched when the fork loads it
        (GPU-239)."""
        pytest.importorskip("moonclip")
        base = "fork-test-" + uuid.uuid4().hex[:8]
        parent_dir = tmp_path / "machine-a" / "base"
        in_bucket(monkeypatch, parent_dir, base + "/base")
        ravex.train_loop(backend="moonclip", checkpoint_every=4, async_save=False, name="base")(
            lambda: train_to(10)
        )()
        import shutil

        shutil.rmtree(tmp_path / "machine-a")

        child_dir = tmp_path / "machine-b" / "child"
        in_bucket(monkeypatch, child_dir, base + "/child")
        seen = {}
        ravex.train_loop(
            backend="moonclip",
            checkpoint_every=4,
            async_save=False,
            fork_from="s3://%s/%s/base" % (BUCKET, base),
            fork_step=8,
        )(lambda: train_to(12, seen=seen))()

        assert seen["start"] == 8

    def test_a_resume_on_a_new_disk_leaves_the_window_forkable(self, tmp_path, monkeypatch):
        """A resume that brought down only what it needed, then trained and
        synced, leaves the bucket naming the steps it never downloaded: a fork
        from one of them still works (GPU-239)."""
        pytest.importorskip("moonclip")
        base = "fork-test-" + uuid.uuid4().hex[:8]
        import shutil

        first = tmp_path / "machine-a" / "run"
        in_bucket(monkeypatch, first, base + "/run")
        ravex.train_loop(backend="moonclip", checkpoint_every=4, async_save=False, name="run")(
            lambda: train_to(10)
        )()
        shutil.rmtree(tmp_path / "machine-a")

        second = tmp_path / "machine-b" / "run"
        in_bucket(monkeypatch, second, base + "/run")
        resumed = {}
        ravex.train_loop(backend="moonclip", checkpoint_every=4, async_save=False, name="run")(
            lambda: train_to(11, seen=resumed)
        )()
        assert resumed["start"] >= 9, resumed
        shutil.rmtree(tmp_path / "machine-b")

        child_dir = tmp_path / "machine-c" / "child"
        in_bucket(monkeypatch, child_dir, base + "/child")
        seen = {}
        ravex.train_loop(
            backend="moonclip",
            checkpoint_every=4,
            async_save=False,
            fork_from="s3://%s/%s/run" % (BUCKET, base),
            fork_step=8,
        )(lambda: train_to(12, seen=seen))()

        assert seen["start"] == 8

    def test_a_prefix_with_nothing_in_it_stops_the_run(self, tmp_path, monkeypatch):
        pytest.importorskip("moonclip")
        base = "fork-test-" + uuid.uuid4().hex[:8]
        in_bucket(monkeypatch, tmp_path / "child", base + "/child")
        with pytest.raises(ResumeStepMissing):
            ravex.train_loop(
                backend="moonclip",
                checkpoint_every=2,
                async_save=False,
                fork_from="s3://%s/%s/nobody" % (BUCKET, base),
            )(lambda: train_to(4))()
        assert [n for n in os.listdir(tmp_path) if n.startswith(".fork-parent-")] == []
