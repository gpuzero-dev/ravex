"""A run sent to the platform's backend while it trains (GPU-156).

The backend here is a small HTTP server in the test process that records what
it is sent, and can be told to be down. What these tests hold Ravex to is the
issue's two rules: training never waits for the network, and a backend that
was unreachable costs nothing once it answers again.
"""

import importlib.util
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch

import ravex
import ravex.runs
from ravex._metrics import METRICS_DIR
from ravex._ship import LEDGER, Shipper


class FakeBackend:
    def __init__(self):
        self.down = False
        # A proxy in front of the backend turning requests away (Cloudflare's
        # 403, error 1010), as opposed to a backend that is down.
        self.refuse = False
        self.refused = 0
        self.user_agents = set()
        self.runs = {}
        self.batches = []
        self.checkpoints = {}
        self.checkpoint_entries = {}
        self.lock = threading.Lock()
        backend = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                backend.user_agents.add(self.headers.get("User-Agent"))
                if backend.refuse:
                    backend.refused += 1
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(b"error code: 1010")
                    return
                if backend.down:
                    self.send_response(503)
                    self.end_headers()
                    return
                parts = self.path.strip("/").split("/")
                with backend.lock:
                    if parts == ["api", "ingest", "runs"]:
                        backend.runs[body["run_id"]] = body
                        status = 200
                    elif parts[3] not in backend.runs:
                        status = 404
                    elif parts[4] == "batches":
                        backend.batches.append((parts[3], body))
                        status = 200
                    else:
                        backend.checkpoints[parts[3]] = [c["step"] for c in body["checkpoints"]]
                        backend.checkpoint_entries[parts[3]] = body["checkpoints"]
                        status = 200
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b"{}")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = "http://127.0.0.1:%d" % self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def points(self, run_id, name):
        with self.lock:
            out = []
            for batch_run, body in self.batches:
                if batch_run != run_id:
                    continue
                for record in body["records"]:
                    if name in record["values"]:
                        out.append(record["step"])
            return out

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def backend():
    server = FakeBackend()
    yield server
    server.close()


def tiny(steps, log=True):
    model = torch.nn.Linear(4, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ravex.track(model=model, optimizer=optimizer)
    for _ in range(steps):
        ravex.batch_boundary()
        loss = model(torch.randn(2, 4)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        if log:
            ravex.log_metrics({"train/loss": loss})


def shipped(storage):
    names = set()
    root = os.path.join(str(storage), METRICS_DIR)
    for segment in os.listdir(root):
        ledger = os.path.join(root, segment, LEDGER)
        if os.path.exists(ledger):
            with open(ledger, encoding="utf-8") as handle:
                names.update("%s/%s" % (segment, line.strip()) for line in handle if line.strip())
    return names


def written(storage):
    root = os.path.join(str(storage), METRICS_DIR)
    return {
        "%s/%s" % (segment, name)
        for segment in os.listdir(root)
        for name in os.listdir(os.path.join(root, segment))
        if name.endswith(".jsonl")
    }


class TestSending:
    def test_a_run_arrives_whole(self, storage, backend):
        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=2,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            tiny(5)

        train()
        run_id = ravex.runs.describe(str(storage))["run_id"]
        document = backend.runs[run_id]
        assert document["status"]["state"] == "finished"
        assert document["store_uri"] == os.path.abspath(str(storage))
        assert backend.points(run_id, "train/loss") == [1, 2, 3, 4, 5]
        assert backend.checkpoints[run_id] == [2, 4, 5]
        # torch.save writes every checkpoint whole and does not measure it.
        assert all(
            entry["is_delta"] is False and entry["size_bytes"] is None
            for entry in backend.checkpoint_entries[run_id]
        )
        # Every chunk written is recorded as confirmed, so a restart resends nothing.
        assert shipped(storage) == written(storage)

    @pytest.mark.skipif(importlib.util.find_spec("moonclip") is None, reason="moonclip not installed")
    def test_moonclip_checkpoints_arrive_with_kind_and_size(self, storage, backend):
        # GPU-382: a delta a step and a full every `checkpoint_every`, and the
        # backend told which is which and how much each takes, instead of a
        # list of steps it stored as fulls of no known size.
        @ravex.train_loop(
            backend="moonclip",
            checkpoint_every=4,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            # A save between the checkpoint at 4 and the end is the delta: the
            # run's last save is a full (GPU-597).
            model = torch.nn.Linear(4, 2)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            ravex.track(model=model, optimizer=optimizer)
            for _ in range(7):
                ravex.batch_boundary()
                if ravex.step() == 5:
                    assert ravex.checkpoint()
                model(torch.randn(2, 4)).sum().backward()
                optimizer.step()
                optimizer.zero_grad()

        train()
        run_id = ravex.runs.describe(str(storage))["run_id"]
        entries = backend.checkpoint_entries[run_id]
        assert entries, "no checkpoint list reached the backend"
        assert any(entry["is_delta"] for entry in entries), entries
        assert any(not entry["is_delta"] for entry in entries), entries
        assert all(entry["size_bytes"] and entry["size_bytes"] > 0 for entry in entries), entries

    @pytest.mark.skipif(importlib.util.find_spec("moonclip") is None, reason="moonclip not installed")
    def test_the_list_reaches_the_backend_before_the_first_checkpoint_step(self, storage, backend, monkeypatch):
        # GPU-504: a save before `checkpoint_every`, which is far ahead - here
        # a forced one; on a GPU, Moonclip's between two checkpoints, or a
        # full whose write ends minutes after its step. The list used to go
        # only at a `checkpoint_every` step or at the end, so a run stopped
        # before it - a machine given back - left checkpoints in its store
        # the backend never heard of. Now it arrives while the run trains,
        # well before either.
        from ravex._runtime import RavexRuntime

        monkeypatch.setattr(RavexRuntime, "LIST_EVERY_SECONDS", 0.2)
        seen = []

        @ravex.train_loop(
            backend="moonclip",
            checkpoint_every=100,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            tiny(5)
            assert ravex.checkpoint()
            run_id = ravex.runs.describe(str(storage))["run_id"]
            deadline = time.time() + 10
            while time.time() < deadline and not backend.checkpoints.get(run_id):
                time.sleep(0.1)
            seen.extend(backend.checkpoints.get(run_id) or [])

        train()
        assert seen, "no checkpoint list reached the backend while the run trained"

    def test_the_same_list_is_not_sent_twice(self, tmp_path):
        shipper = Shipper("http://127.0.0.1:9", str(tmp_path))
        try:
            shipper.checkpoints([{"step": 3, "is_delta": False, "size_bytes": 9}])
            with shipper._condition:
                shipper._checkpoints = None  # as if it had gone out
            shipper.checkpoints([{"step": 3, "is_delta": False, "size_bytes": 9}])
            assert shipper._checkpoints is None
            shipper.checkpoints([{"step": 3, "is_delta": False, "size_bytes": 9}, 4])
            assert shipper._checkpoints == [{"step": 3, "is_delta": False, "size_bytes": 9}, {"step": 4}]
        finally:
            shipper.close(timeout=0)

    def test_a_step_given_twice_is_its_last_entry(self, tmp_path):
        shipper = Shipper("http://127.0.0.1:9", str(tmp_path))
        try:
            shipper.checkpoints([
                {"step": 4, "is_delta": True, "size_bytes": 10},
                3,
                {"step": 4, "is_delta": False, "size_bytes": 99},
            ])
            assert shipper._checkpoints == [
                {"step": 3},
                {"step": 4, "is_delta": False, "size_bytes": 99},
            ]
        finally:
            shipper.close(timeout=0)

    def test_the_token_never_reaches_the_document(self, storage, backend):
        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=10_000,
            metrics_endpoint=backend.url,
            metrics_token="s3cret",
        )
        def train():
            tiny(2)

        train()
        with open(os.path.join(str(storage), "run.json"), encoding="utf-8") as handle:
            assert "s3cret" not in handle.read()
        (document,) = backend.runs.values()
        assert "s3cret" not in json.dumps(document)

    def test_a_crash_is_not_reported_as_finished(self, storage, backend):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, metrics_endpoint=backend.url)
        def train():
            tiny(2)
            raise RuntimeError("the loss went NaN and the script gave up")

        with pytest.raises(RuntimeError):
            train()
        (document,) = backend.runs.values()
        assert document["status"]["state"] == "failed"
        assert ravex.runs.describe(str(storage))["status"]["state"] == "failed"

    def test_it_does_not_call_itself_python_urllib(self, storage, backend):
        # Cloudflare refuses urllib's default name as a bot's, before the
        # request reaches the backend (GPU-193).
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, metrics_endpoint=backend.url)
        def train():
            tiny(2)

        train()
        assert backend.user_agents == {"ravex"}

    def test_without_an_endpoint_nothing_is_sent(self, storage, backend):
        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000)
        def train():
            tiny(2)

        train()
        assert backend.runs == {} and backend.batches == []


class TestUnreachable:
    def test_training_does_not_wait_for_a_backend_that_is_down(self, storage, backend):
        backend.down = True

        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=10_000,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            started = time.monotonic()
            tiny(20)
            return time.monotonic() - started

        # The loop itself: a request timing out inside a step would show here.
        assert train() < 5.0
        assert backend.batches == []
        # And nothing was lost: every chunk is still on disk, none marked sent.
        assert written(storage) and not shipped(storage)

    def test_a_refused_run_is_tried_again_not_given_up(self, storage, backend):
        # What the first run on a hosted backend hit (GPU-193): a proxy
        # refused the run's description, the refusal ended the sending
        # thread, and nothing more went out for the rest of the run.
        backend.refuse = True

        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=10_000,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            tiny(3)
            deadline = time.monotonic() + 10
            while not backend.refused and time.monotonic() < deadline:
                time.sleep(0.05)
            backend.refuse = False

        train()
        assert backend.refused
        run_id = ravex.runs.describe(str(storage))["run_id"]
        assert backend.runs[run_id]["status"]["state"] == "finished"
        assert backend.points(run_id, "train/loss") == [1, 2, 3]

    def test_what_was_left_unsent_goes_first_next_time(self, storage, backend):
        backend.down = True

        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=5,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def first():
            tiny(5)

        first()
        run_id = ravex.runs.describe(str(storage))["run_id"]
        assert backend.points(run_id, "train/loss") == []

        backend.down = False

        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=5,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def second():
            tiny(3)

        second()
        # The first execution's points arrived, once, and the second's after them.
        assert backend.points(run_id, "train/loss") == [1, 2, 3, 4, 5, 6, 7, 8]
        assert shipped(storage) == written(storage)

    def test_a_run_that_ended_while_the_backend_was_down_is_sent_by_ravex_ship(self, storage, backend):
        # What the platform's first end-to-end run hit: the backend went down
        # mid-run and came back as the run finished. Closing makes one more
        # attempt and leaves the rest on disk "for the next execution" - which a
        # finished run never gets, so the backend kept a run stuck at `running`
        # with four fifths of its points missing. `ravex ship` is that next
        # execution without the training.
        from ravex._cli import main

        backend.down = True

        @ravex.train_loop(
            backend="torch_save",
            checkpoint_every=10_000,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint=backend.url,
        )
        def train():
            tiny(6)

        train()
        run_id = ravex.runs.describe(str(storage))["run_id"]
        assert backend.points(run_id, "train/loss") == []

        backend.down = False
        assert main(["ship", "--storage", str(storage), "--endpoint", backend.url, "--wait", "10"]) == 0
        assert backend.points(run_id, "train/loss") == [1, 2, 3, 4, 5, 6]
        assert backend.runs[run_id]["status"]["state"] == "finished"
        # And what a resume can pick: the final checkpoint, read off the store.
        assert backend.checkpoints[run_id] == [6]
        assert shipped(storage) == written(storage)

        # Again, with nothing left: nothing is sent twice.
        assert main(["ship", "--storage", str(storage), "--endpoint", backend.url]) == 0
        assert backend.points(run_id, "train/loss") == [1, 2, 3, 4, 5, 6]

    def test_ravex_ship_says_so_when_the_backend_is_still_down(self, storage, backend, capsys):
        from ravex._cli import main

        backend.down = True

        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, metrics_endpoint=backend.url)
        def train():
            tiny(2)

        train()
        assert main(["ship", "--storage", str(storage), "--endpoint", backend.url, "--wait", "2"]) == 1
        assert "did not reach" in capsys.readouterr().err
        # Nothing marked as sent, so the next attempt still has all of it.
        assert not shipped(storage)

    def test_a_cluster_without_internet_ships_from_the_login_node(self, storage, backend):
        # A Slurm cluster whose compute nodes have no network (GPU-541): the run
        # cannot even resolve its endpoint, and `ravex ship` on the login node,
        # over the shared store, sends it - while it trains, after it ends and
        # after a resume, each point once and all of it as one run.
        from ravex._cli import main

        ship = ["ship", "--storage", str(storage), "--endpoint", backend.url, "--wait", "10"]
        # .invalid never resolves (RFC 2606): what a node without DNS sees.
        options = dict(
            backend="torch_save",
            checkpoint_every=10_000,
            metrics_chunk_every=0,
            system_metrics_every=0,
            metrics_endpoint="http://ravex-test.invalid",
        )

        @ravex.train_loop(**options)
        def first():
            started = time.monotonic()
            shipping = 0.0
            model = torch.nn.Linear(4, 2)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            ravex.track(model=model, optimizer=optimizer)
            for step in range(8):
                if step == 4:
                    # Half the run on disk, then a ship from "the login node".
                    shipping = time.monotonic()
                    time.sleep(1.5)
                    assert main(ship) == 0
                    assert backend.batches, "the mid-run ship sent nothing"
                    shipping = time.monotonic() - shipping
                ravex.batch_boundary()
                loss = model(torch.randn(2, 4)).sum()
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                ravex.log_metrics({"train/loss": loss})
            # The training alone: the ship stands in for the login node.
            return time.monotonic() - started - shipping

        # The loop does not feel an endpoint it cannot reach.
        assert first() < 5.0
        assert main(ship) == 0
        run_id = ravex.runs.describe(str(storage))["run_id"]
        assert backend.points(run_id, "train/loss") == list(range(1, 9))

        @ravex.train_loop(**options)
        def second():
            tiny(3)

        second()
        assert main(ship) == 0
        assert backend.points(run_id, "train/loss") == list(range(1, 12))
        assert list(backend.runs) == [run_id]
        assert backend.runs[run_id]["status"]["state"] == "finished"
        assert shipped(storage) == written(storage)

    def test_two_ships_on_one_store_do_not_both_send(self, storage, backend, capsys):
        # A cron on the login node that fires again before the last ship ended
        # (GPU-541): the second one leaves the store to the first.
        from ravex._cli import main
        from ravex._ship import lock_store

        backend.down = True

        @ravex.train_loop(backend="torch_save", checkpoint_every=10_000, metrics_endpoint=backend.url)
        def train():
            tiny(2)

        train()
        backend.down = False
        ship = ["ship", "--storage", str(storage), "--endpoint", backend.url, "--wait", "10"]
        held = lock_store(str(storage))
        assert held is not None
        try:
            assert main(ship) == 1
            assert "another ravex ship" in capsys.readouterr().err
            assert backend.runs == {} and backend.batches == []
        finally:
            held.close()
        # Gone with the one that held it, not left behind.
        assert main(ship) == 0
        run_id = ravex.runs.describe(str(storage))["run_id"]
        assert backend.points(run_id, "train/loss") == [1, 2]

    def test_ravex_ship_refuses_a_directory_that_is_not_a_store(self, tmp_path, backend):
        from ravex._cli import main

        assert main(["ship", "--storage", str(tmp_path), "--endpoint", backend.url]) == 2
        assert backend.runs == {}

    def test_a_backend_that_comes_back_gets_the_backlog(self, tmp_path, backend):
        store = tmp_path / "store"
        segment = store / METRICS_DIR / "0000000000001-host-1-r0-abcdef12"
        segment.mkdir(parents=True)
        (store / "run.json").write_text(json.dumps({"run_id": "r-1", "name": "n"}))
        header = {"segment": segment.name, "format": 1, "rank": 0, "start_step": 0, "time": 1.0}
        (segment / "000000.jsonl").write_text(json.dumps(header) + "\n")
        (segment / "000001.jsonl").write_text(
            "\n".join(json.dumps({"step": s, "time": 1.0, "values": {"x": s}}) for s in (1, 2)) + "\n"
        )

        backend.down = True
        shipper = Shipper(backend.url, str(store), recover=True)
        time.sleep(1.5)
        assert backend.batches == []
        backend.down = False
        shipper.close(timeout=40)
        assert backend.points("r-1", "x") == [1, 2]
        assert shipper.pending == 0


class TestTheStoresAddress:
    """What `ravex ship` calls a store it did not open itself (GPU-159).

    The agent ships a finished run from its local copy; for a run in a bucket,
    the address the platform keeps has to stay the bucket's, or a resume on
    another machine is sent to a path that went with the first one.
    """

    def write_run(self, store, storage):
        os.makedirs(store, exist_ok=True)
        with open(os.path.join(store, "run.json"), "w", encoding="utf-8") as handle:
            json.dump({"run_id": "r-1", "config": {"storage": storage}}, handle)

    def test_a_store_in_a_bucket_keeps_its_bucket_address(self, tmp_path):
        from ravex._ship import recorded_store_uri

        store = str(tmp_path / "harold-001")
        self.write_run(store, {"type": "r2", "bucket": "gpuzero", "prefix": "runs/harold-001", "path": store})
        assert recorded_store_uri(store) == "s3://gpuzero/runs/harold-001"
        assert Shipper("http://127.0.0.1:9", store).store_uri == "s3://gpuzero/runs/harold-001"

    def test_a_local_store_is_its_path(self, tmp_path):
        from ravex._ship import recorded_store_uri

        store = str(tmp_path / "local")
        self.write_run(store, {"type": "local", "path": store})
        assert recorded_store_uri(store) is None
        assert Shipper("http://127.0.0.1:9", store).store_uri == os.path.abspath(store)

    def test_an_address_given_wins(self, tmp_path):
        store = str(tmp_path / "harold-001")
        self.write_run(store, {"type": "r2", "bucket": "gpuzero", "prefix": "runs/harold-001"})
        assert Shipper("http://127.0.0.1:9", store, store_uri="s3://other/x").store_uri == "s3://other/x"


def test_a_checkpoint_lists_the_store_off_the_training_thread(tmp_path):
    """GPU-517: at a checkpoint the status went out with the store's list, on
    the training thread, and listing waits for the write in flight - the
    checkpoint's own. On deepseek-1b a 9.5 GB full held the loop for the 80 s
    of its write. The listing thread sends it now, and the checkpoint returns."""
    import threading

    from ravex._config import RavexConfig
    from ravex._runtime import RavexRuntime

    config = RavexConfig()
    config.storage.path = str(tmp_path)
    runtime = RavexRuntime(config)
    listed = []
    writer_done = threading.Event()

    class Writing:
        def known_checkpoints(self):
            listed.append(threading.current_thread().name)
            writer_done.wait(10)
            return []

    class Shipper:
        def checkpoints(self, entries):
            pass

    runtime._backend = Writing()
    runtime._shipper = Shipper()
    runtime._run_record = {"run_id": "r"}
    runtime._listing_stop = threading.Event()
    runtime._listing_thread = threading.Thread(
        target=runtime._keep_listing, args=(runtime._listing_stop,), name="ravex-checkpoint-list", daemon=True
    )
    runtime._listing_thread.start()
    try:
        started = time.monotonic()
        runtime._record_status("running")
        assert time.monotonic() - started < 1, "the checkpoint waited for the store's listing"
        deadline = time.monotonic() + 5
        while not listed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert listed == ["ravex-checkpoint-list"], listed
    finally:
        writer_done.set()
        runtime._stop_listing()
