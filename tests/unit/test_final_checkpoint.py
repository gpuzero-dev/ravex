"""The final checkpoint of a training function that returns.

The registry holds everything weakly, and the decorator writes the final
checkpoint in its ``finally`` — by which point a function that *returned* has
already released its locals. Until the fix this wrote a checkpoint with no
weights and no optimizer, and it was the newest one: the next run resumed onto
initial weights at the final step. Every test below is a run that returns
normally, which is the case the rest of the suite never had, because every
other test either keeps the model alive or is killed.
"""

import gc
import importlib.util
import weakref

import pytest
import torch

import ravex
from ravex._backends import TorchSaveBackend, get_backend
from ravex._config import RavexConfig

HAVE_MOONCLIP = importlib.util.find_spec("moonclip") is not None


def backend_at(storage):
    config = RavexConfig()
    config.storage.path = str(storage)
    config.backend = "torch_save"
    config._normalize()
    return TorchSaveBackend(config)


def returning_run(steps, checkpoint_every, seen):
    """Train and return, keeping nothing but copies of the final weights."""

    @ravex.train_loop(backend="torch_save", checkpoint_every=checkpoint_every)
    def train():
        torch.manual_seed(0)
        model = torch.nn.Linear(4, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        seen["started_at"] = None
        for _ in range(steps):
            model(torch.randn(2, 4)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()
            if seen["started_at"] is None:
                seen["started_at"] = ravex.step() - 1
        seen["weight"] = model.weight.detach().clone()
        seen["model"] = weakref.ref(model)

    train()


def test_the_final_checkpoint_carries_the_weights_and_the_optimizer(storage):
    seen = {}
    returning_run(steps=10, checkpoint_every=4, seen=seen)

    state = backend_at(storage).load_step(10)
    assert state is not None, "no final checkpoint was written"
    assert state["models"], "the final checkpoint has no weights"
    assert state["optimizers"], "the final checkpoint has no optimizer"

    (weights,) = state["models"].values()
    assert torch.equal(weights["weight"], seen["weight"]), (
        "the final checkpoint holds weights from before the last steps"
    )


def test_a_run_shorter_than_the_cadence_still_saves_on_return(storage):
    """No periodic checkpoint to pin at, so the pin comes from the first step."""
    seen = {}
    returning_run(steps=3, checkpoint_every=100, seen=seen)

    state = backend_at(storage).load_step(3)
    assert state is not None and state["models"]


def test_the_next_run_resumes_onto_the_trained_weights(storage):
    first = {}
    returning_run(steps=10, checkpoint_every=4, seen=first)

    second = {}
    returning_run(steps=2, checkpoint_every=4, seen=second)

    assert second["started_at"] == 10, "the second run did not resume"
    state = backend_at(storage).load_step(10)
    (weights,) = state["models"].values()
    assert torch.equal(weights["weight"], first["weight"]), (
        "the checkpoint the second run resumed from is not where the first ended"
    )
    later = backend_at(storage).load_step(12)
    assert later is not None and later["models"]


def test_nothing_is_kept_alive_after_the_run(storage):
    """The pin is a bounded exception to the weak registry, not a leak."""
    seen = {}
    returning_run(steps=10, checkpoint_every=4, seen=seen)
    gc.collect()
    assert seen["model"]() is None, "Ravex kept the model alive past shutdown"

@pytest.mark.skipif(not HAVE_MOONCLIP, reason="moonclip not installed")
def test_a_moonclip_run_ends_on_a_full(storage):
    """The last save is the one a resume or a fork reads (GPU-597).

    With Moonclip the delta window saves every step, so the run's last step
    is usually already saved - as a delta - when the training function
    returns, and the final checkpoint used to be skipped as a repeat.
    """

    @ravex.train_loop(backend="moonclip", checkpoint_every=4)
    def train():
        torch.manual_seed(0)
        model = torch.nn.Linear(256, 256)
        # Weights that barely move, so a delta pays off and the store holds one.
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-9)
        for _ in range(10):
            model(torch.randn(2, 256)).sum().backward()
            optimizer.step()
            optimizer.zero_grad()

    train()

    config = RavexConfig()
    config.storage.path = str(storage)
    config.backend = "moonclip"
    config._normalize()
    backend = get_backend(config)
    try:
        assert backend.latest_step() == 10
        assert 10 not in backend.delta_steps(), "the run ended on a delta"
    finally:
        backend.close()


def stopped_run(steps, accumulate=1, stop_at=None, where=None, error=KeyboardInterrupt):
    """Train over a DataLoader with dropout, ten batches an epoch, and return
    the final weights; or raise ``error`` at micro-batch ``stop_at`` of the run."""
    out = {}

    @ravex.train_loop(backend="torch_save", checkpoint_every=100, max_steps=steps)
    def train():
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 1))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        data = torch.utils.data.TensorDataset(torch.randn(20, 4))
        loader = torch.utils.data.DataLoader(data, batch_size=2, shuffle=True)
        seen = 0
        for _ in range(100):
            for (inputs,) in loader:
                seen += 1
                if (seen, "drawn") == (stop_at, where):
                    raise error
                model(inputs).pow(2).mean().backward()
                if (seen, "backward") == (stop_at, where):
                    raise error
                if seen % accumulate == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                if (seen, "stepped") == (stop_at, where):
                    raise error
            if ravex.step() >= steps:
                break
        out["weights"] = [p.detach().clone() for p in model.parameters()]

    train()
    return out.get("weights")


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("where", ["drawn", "backward", "stepped"])
@pytest.mark.parametrize(
    "accumulate, stop_at",
    [(1, 6), (1, 10), (1, 11), (2, 5), (2, 6)],
    ids=["mid-epoch", "epoch-end", "epoch-start", "first-micro-batch", "second-micro-batch"],
)
def test_a_run_stopped_inside_an_iteration_trains_every_batch_once(
    storage, accumulate, stop_at, where, error
):
    """A Ctrl-C or an error lands anywhere, not at the top of an iteration. The
    batch the loop had drawn and not stepped on was saved as trained, and the
    resume went on from the one after it."""
    import shutil

    reference = stopped_run(12, accumulate)
    shutil.rmtree(storage)

    with pytest.raises(error):
        stopped_run(12, accumulate, stop_at, where, error)
    resumed = stopped_run(12, accumulate)

    assert all(torch.equal(a, b) for a, b in zip(reference, resumed))


@pytest.mark.parametrize("first_stop", [6, 10])
def test_a_second_stop_before_any_new_step_costs_nothing(storage, first_stop):
    """The resumed run is stopped on its first batch, in the middle of an epoch
    and right after the one a resume skips whole."""
    import shutil

    reference = stopped_run(12)
    shutil.rmtree(storage)

    with pytest.raises(KeyboardInterrupt):
        stopped_run(12, 1, first_stop, "stepped")
    with pytest.raises(KeyboardInterrupt):
        stopped_run(12, 1, 1, "backward")
    resumed = stopped_run(12)

    assert all(torch.equal(a, b) for a, b in zip(reference, resumed))
