"""Properties of the data split, the NumPy-free codecs, placements and config (GPU-568).

Every bug fixed in these subjects becomes a property here, and every invariant
they rest on without saying so is written down with the property that is its
evidence, or the counterexample that shows it does not hold. The approach is
the one Moonclip took (its ``INVARIANTS.md``, GPU-564): a property is a seeded
loop over many random inputs, and a failure names the seed and the input, so
it can be replayed by hand.

No ``hypothesis``: Ravex depends on PyYAML and nothing else, and its tests do
not get a dependency the package does not have. The loops are
``for seed in range(N): rng = random.Random(seed)``, sized so the whole file
runs in a few seconds; ``RAVEX_PROPERTY_CASES=2000`` runs a longer hunt.

Everything here is one process, as ``tests/unit`` requires. The object
collectives are driven by a fake ``torch.distributed`` whose ranks are threads
meeting at a barrier: the code under test runs as it does on a network, and
nothing leaves the process.

A property that fails on the code as it stands is kept, marked
``xfail(strict=True)`` with the smallest counterexample in its reason, so the
day it is fixed the suite says so.
"""

from __future__ import annotations

import copy
import inspect
import math
import os
import pickle
import random
import re
import struct
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402
from torch.utils.data import RandomSampler  # noqa: E402
from torch.utils.data.distributed import DistributedSampler  # noqa: E402

from ravex._config import _OUTER_BLOCK_FORMATS, _SAVE_DTYPES, RavexConfig, StorageConfig  # noqa: E402
from ravex._dist import collectives  # noqa: E402
from ravex._dist.collectives import _all_gather_object, _broadcast_object, _inferred_global_shape  # noqa: E402
from ravex._dist.membership import state_digest  # noqa: E402
from ravex._dist.replication import _wire_buffer, _wire_tensor  # noqa: E402
from ravex._dist.reshard import (  # noqa: E402
    ReshardUnsupported,
    check_covered,
    decode_placements,
    encode_placement,
    offsets_from_lengths,
    plan_reshard,
    shard_dim,
)
from ravex._patches import attach_tracker  # noqa: E402
from ravex._sampler import NodeShare, _run_seed  # noqa: E402


def cases(default: int) -> int:
    """How many random inputs a property draws: ``default``, or the hunt's."""
    raw = os.environ.get("RAVEX_PROPERTY_CASES")
    return max(1, int(raw)) if raw else default


# ─── the data split (GPU-417, GPU-213) ─────────────────────────────────────


def node_settings(member, nodes, job="run-1"):
    """The settings a node of the platform gets: its place, and how many start."""
    return SimpleNamespace(outer_loop=True, outer_member=member, outer_min_nodes=nodes, outer_job=job)


def test_starting_nodes_read_disjoint_strided_parts_that_cover_the_epoch():
    """GPU-417: every node of a run read the same data, so the round averaged
    N copies of one node's work.

    Node ``j`` of ``k`` keeps positions ``j, j + k, ...`` of one order that
    every node draws alike (the run's seed when the script gave no generator,
    the script's own otherwise), so over any epoch the parts are pairwise
    disjoint and their union is the dataset - the cut ``DistributedSampler``
    makes, without its padding, since a part here may be one index shorter.
    That includes a dataset smaller than the number of nodes, where some parts
    are empty, and an epoch after the first, where the generator has moved.
    """
    for seed in range(cases(150)):
        rng = random.Random(seed)
        n = rng.randint(1, 40)
        nodes = rng.randint(2, 6)
        epochs = rng.randint(1, 3)
        script_seed = rng.choice([None, rng.randrange(2**31)])
        shuffle = rng.random() < 0.8
        case = dict(seed=seed, n=n, nodes=nodes, epochs=epochs, script_seed=script_seed, shuffle=shuffle)

        def generator():
            return None if script_seed is None else torch.Generator().manual_seed(script_seed)

        # The order every node's part is cut from: what one node alone draws
        # from the same generator, epoch after epoch. A script that gave no
        # generator gets the run's seed on the sampler itself, and no
        # DataLoader is in the way: `DataLoader(generator=...)` draws a base
        # seed from that generator before the sampler's first permutation, so
        # building the reference with one would compare against an order no
        # node ever draws (GPU-568).
        reference = None
        if shuffle and script_seed is None:
            reference_generator = torch.Generator().manual_seed(_run_seed("run-1"))
            orders = [
                [int(i) for i in RandomSampler(range(n), generator=reference_generator)]
                for _ in range(epochs)
            ]
        else:
            reference_generator = generator()
            reference = DataLoader(range(n), batch_size=1, shuffle=shuffle, generator=reference_generator)
            orders = [[int(b) for batch in reference for b in batch] for _ in range(epochs)]

        parts = []
        for member in range(nodes):
            built = DataLoader(range(n), batch_size=1, shuffle=shuffle, generator=generator())
            attach_tracker(built, node_settings(member, nodes))
            sampler = built.batch_sampler.sampler
            assert isinstance(sampler, NodeShare), case
            parts.append([[int(b) for batch in built for b in batch] for _ in range(epochs)])
            assert len(sampler) == len(parts[-1][-1]), case

        for epoch in range(epochs):
            for member in range(nodes):
                assert parts[member][epoch] == orders[epoch][member::nodes], (case, epoch, member)
            union = [i for member in range(nodes) for i in parts[member][epoch]]
            assert sorted(union) == list(range(n)), (case, epoch, "the parts overlap or miss samples")


def test_a_distributed_sampler_widened_across_nodes_is_the_run_wide_one_torch_would_build():
    """GPU-213 (4705831): a script's own ``DistributedSampler`` split the data
    among one node's processes and was left alone, so rank 0 of every node read
    the same samples and the outer loop averaged copies.

    Widened, process ``r`` of ``p`` on node ``j`` of ``k`` must read exactly
    what ``DistributedSampler(num_replicas=k*p, rank=j*p+r)`` reads with the
    same seed, shuffle, ``drop_last`` and epoch - padding and dropping
    included - whatever the dataset size, divisible or not, smaller than the
    world or not. Then, without padding, the parts are pairwise disjoint and
    cover the epoch (all of it, or all but the dropped tail).
    """
    for seed in range(cases(150)):
        rng = random.Random(seed)
        nodes = rng.randint(2, 4)
        local = rng.randint(1, 4)
        n = rng.randint(1, 50)
        shuffle = rng.random() < 0.7
        drop_last = rng.random() < 0.5
        sampler_seed = rng.randrange(1000)
        epoch = rng.randint(0, 5)
        world = nodes * local
        case = dict(seed=seed, nodes=nodes, local=local, n=n, shuffle=shuffle, drop_last=drop_last,
                    sampler_seed=sampler_seed, epoch=epoch)

        seen = []
        for member in range(nodes):
            for rank in range(local):
                sampler = DistributedSampler(range(n), num_replicas=local, rank=rank, shuffle=shuffle,
                                             seed=sampler_seed, drop_last=drop_last)
                built = DataLoader(range(n), batch_size=1, sampler=sampler)
                attach_tracker(built, node_settings(member, nodes))
                sampler.set_epoch(epoch)
                got = [int(b) for batch in built for b in batch]
                torch_own = DistributedSampler(range(n), num_replicas=world, rank=member * local + rank,
                                               shuffle=shuffle, seed=sampler_seed, drop_last=drop_last)
                torch_own.set_epoch(epoch)
                assert got == list(torch_own), (case, member, rank)
                assert len(sampler) == len(torch_own), (case, member, rank)
                seen.append(got)

        flat = [i for part in seen for i in part]
        if n % world == 0 or drop_last:
            assert len(flat) == len(set(flat)), (case, "two processes read the same sample")
            assert len(flat) == n - n % world, case
        else:
            assert set(flat) == set(range(n)), (case, "a sample nobody read")


def _read_epochs(built, user_epochs, distributed, stop_after=None):
    """The user's loop, ``for epoch in range(E): set_epoch(epoch); for batch``,
    with the one thing Ravex's dataloader wrapper adds: an epoch whose whole
    pass a resume skipped rolls straight into the next (``advance_epoch``).

    Returns the batches read, and with ``stop_after`` also the sampler's saved
    state and the user's epoch counter at the moment of the stop.
    """
    tracked = built._ravex_sampler
    read = []

    def one_pass():
        yielded = 0
        for batch in built:
            read.append([int(i) for i in batch])
            tracked.note_consumed()
            yielded += 1
            if stop_after is not None and len(read) == stop_after:
                return yielded, True
        return yielded, False

    for epoch in range(user_epochs):
        if distributed is not None:
            distributed.set_epoch(epoch)
        yielded, stopped = one_pass()
        if stopped:
            return read, tracked.state(), epoch
        if yielded == 0 and tracked.skipped_whole_epoch:
            tracked.advance_epoch()
            yielded, stopped = one_pass()
            if stopped:
                return read, tracked.state(), epoch
    return read, None, user_epochs


def test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run():
    """GPU-519, GPU-367, GPU-275: resumes that landed one batch off. The fix
    each time was in how the position is counted; the invariant is one.

    Stop after any ``k`` batches - mid-epoch, on the last batch of an epoch,
    on the first of the next - save the sampler's state, build the loader
    again as the script would, restore, and run the user's loop again from
    epoch 0: what comes out must start with exactly the batches the
    uninterrupted run read after its ``k``-th. Over a shuffled loader (whose
    order is the generator's), a node's part (GPU-417), and a
    ``DistributedSampler`` (whose order is ``seed + epoch``, shifted on
    resume so the user's counter restarting at 0 does not replay epochs).
    """
    for seed in range(cases(120)):
        rng = random.Random(seed)
        kind = rng.choice(["shuffled", "node_part", "distributed"])
        n = rng.randint(1, 30)
        batch = rng.randint(1, 5)
        drop_last = rng.random() < 0.3
        epochs = rng.randint(1, 3)
        shuffle = rng.random() < 0.8
        script_seed = rng.choice([None, rng.randrange(2**31)])
        nodes = rng.randint(2, 4)
        member = rng.randrange(nodes)
        torch_seed = rng.randrange(2**31)
        case = dict(seed=seed, kind=kind, n=n, batch=batch, drop_last=drop_last, epochs=epochs,
                    shuffle=shuffle, script_seed=script_seed, nodes=nodes, member=member)

        def build():
            # The global RNG seeds an unseeded loader's generator; reseeding
            # it makes the first run and the resumed one the same script.
            torch.manual_seed(torch_seed)
            generator = None if script_seed is None else torch.Generator().manual_seed(script_seed)
            if kind == "distributed":
                sampler = DistributedSampler(range(n), num_replicas=2, rank=member % 2, shuffle=shuffle,
                                             seed=torch_seed % 1000)
                built = DataLoader(range(n), batch_size=batch, sampler=sampler, drop_last=drop_last)
                attach_tracker(built, node_settings(member, nodes) if rng_nodes else None)
                return built, sampler
            built = DataLoader(range(n), batch_size=batch, shuffle=shuffle, generator=generator,
                               drop_last=drop_last)
            attach_tracker(built, node_settings(member, nodes) if kind == "node_part" else None)
            return built, None

        rng_nodes = rng.random() < 0.5
        whole, _, _ = _read_epochs(*_with_epochs(build(), epochs))
        if not whole:
            continue
        stop = rng.randint(1, len(whole))
        before, state, stopped_in = _read_epochs(*_with_epochs(build(), epochs), stop_after=stop)
        assert before == whole[:stop], case

        resumed_loader, distributed = build()
        resumed_loader._ravex_sampler.restore(state)
        resumed, _, _ = _read_epochs(resumed_loader, epochs - stopped_in, distributed)
        rest = whole[stop:]
        assert resumed[: len(rest)] == rest, dict(case, stop=stop, rest=rest, resumed=resumed)


def _with_epochs(built_and_sampler, epochs):
    built, distributed = built_and_sampler
    return built, epochs, distributed


# ─── the NumPy-free codecs (0.0.5, GPU-126, 0.1.0, GPU-213) ────────────────


@pytest.fixture
def no_numpy(monkeypatch):
    """An interpreter where ``tensor.numpy()`` raises, as on an image without
    NumPy or a free-threaded build: the configuration every one of these bugs
    shipped to and none of the dev boxes has. Torch's object collectives and
    every ``.numpy()`` left in a codec fail here exactly as they did there."""

    def unavailable(self, *args, **kwargs):
        raise RuntimeError("Numpy is not available")

    monkeypatch.setattr(torch.Tensor, "numpy", unavailable)
    monkeypatch.setattr(collectives, "_torch_numpy", False)


class ThreadWorld:
    """A fake ``torch.distributed`` whose ranks are threads.

    ``all_gather`` and ``broadcast`` meet at a barrier and copy each other's
    tensors, which is all the object collectives ask of a process group; the
    wire format, the padding and the decode are the code under test's own.
    """

    def __init__(self, size):
        self.size = size
        self.barrier = threading.Barrier(size, timeout=20)
        self.slots = [None] * size
        self.local = threading.local()

    def get_rank(self, group=None):
        return self.local.rank

    def get_world_size(self, group=None):
        return self.size

    def get_backend(self, group=None):
        return "gloo"

    def all_gather(self, outputs, tensor, group=None):
        self.slots[self.local.rank] = tensor.clone()
        self.barrier.wait()
        for output, slot in zip(outputs, self.slots):
            output.copy_(slot)
        self.barrier.wait()

    def broadcast(self, tensor, src, group=None):
        if self.local.rank == src:
            self.slots[src] = tensor.clone()
        self.barrier.wait()
        if self.local.rank != src:
            tensor.copy_(self.slots[src])
        self.barrier.wait()

    def run(self, work):
        results = [None] * self.size
        errors = []

        def rank_main(rank):
            self.local.rank = rank
            try:
                results[rank] = work(rank)
            except BaseException as exc:  # reported below, with the rank
                errors.append((rank, exc))
                self.barrier.abort()

        threads = [threading.Thread(target=rank_main, args=(rank,)) for rank in range(self.size)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0][1]
        return results


#: Every dtype a state holds, with the ones a byte codec gets wrong first:
#: two bytes wide (float16, bfloat16), one bit wide (bool), complex.
DTYPES = [torch.float32, torch.float64, torch.float16, torch.bfloat16, torch.int8, torch.uint8,
          torch.int16, torch.int32, torch.int64, torch.bool, torch.complex64]


def flat_row(tensor):
    """The tensor's elements in one row, stride 1 even for a single element.

    ``reshape(-1)`` keeps the stride of a tensor torch considers contiguous
    for having one element, and neither ``contiguous()`` nor ``clone()``
    normalises that, so a byte view over it refuses to be made.
    """
    row = tensor.detach().reshape(-1)
    if row.numel() == 0 or row.stride(-1) == 1:
        return row
    return torch.empty(row.numel(), dtype=row.dtype).copy_(row)


def tensor_bytes(tensor):
    """A tensor's dtype, shape and raw bytes, read without NumPy."""
    flat = tensor.detach().reshape(-1)
    if flat.numel() == 0:
        # An empty tensor is contiguous with whatever stride it was sliced
        # to, so ``reshape(-1)`` keeps that stride and ``view(uint8)`` refuses
        # it. There are no bytes to read.
        return str(tensor.dtype), tuple(tensor.shape), b""
    return str(tensor.dtype), tuple(tensor.shape), bytes(flat_row(tensor).view(torch.uint8).tolist())


def random_tensor(rng, dtype=None):
    """A tensor of random bytes: NaNs with any payload, -0.0, denormals and
    all. 0-d, empty and non-contiguous ones come up often on purpose."""
    dtype = dtype or rng.choice(DTYPES)
    ndim = rng.choice([0, 1, 1, 2, 3])
    shape = [rng.randint(0, 4) for _ in range(ndim)]
    strided = ndim >= 1 and rng.random() < 0.4
    if strided:
        shape[-1] = shape[-1] * 2
    numel = math.prod(shape)
    size = torch.empty((), dtype=dtype).element_size()
    if dtype is torch.bool:
        raw = [rng.randint(0, 1) for _ in range(numel)]
    else:
        raw = [rng.randrange(256) for _ in range(numel * size)]
    tensor = torch.tensor(raw, dtype=torch.uint8).view(dtype).reshape(shape)
    if strided:
        tensor = tensor[..., ::2]
    elif ndim >= 2 and rng.random() < 0.5:
        tensor = tensor.transpose(0, -1)
    return tensor


def random_payload(rng, depth=0):
    """A random picklable value of the kind the collectives carry: steps,
    names, flags, nested records, tensors."""
    leaves = [
        lambda: rng.randint(-(2**70), 2**70),
        lambda: struct.unpack("<d", rng.randbytes(8))[0],
        lambda: "".join(rng.choice("abcé✓\x00 /") for _ in range(rng.randint(0, 8))),
        lambda: rng.randbytes(rng.randint(0, 16)),
        lambda: rng.choice([None, True, False]),
        lambda: random_tensor(rng),
    ]
    if depth >= 3 or rng.random() < 0.4:
        return rng.choice(leaves)()
    shape = rng.choice(["dict", "list", "tuple"])
    items = [random_payload(rng, depth + 1) for _ in range(rng.randint(0, 4))]
    if shape == "dict":
        return {f"k{i}": item for i, item in enumerate(items)}
    return items if shape == "list" else tuple(items)


def same(a, b):
    """Bit-for-bit equality, including NaN payloads and the sign of zero."""
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return tensor_bytes(a) == tensor_bytes(b)
    if isinstance(a, float):
        return struct.pack("<d", a) == struct.pack("<d", b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def test_all_gather_object_without_numpy_hands_every_rank_every_value_bit_for_bit(no_numpy):
    """0.0.5 (77168ee, 3400c90): ``all_gather_object`` decodes with
    ``.numpy()``, and on an install without NumPy every object collective
    raised after the wire work was done. The replacement pads every rank's
    pickle to the widest and gathers the lengths first.

    Whatever each rank holds - payloads of different lengths, empty ones,
    tensors of every dtype, NaN payloads - every rank gets every rank's value
    back, in rank order, bit for bit; and the bytes are the ones torch's own
    path would put on the wire, so a rank with NumPy and one without meet.
    """
    for seed in range(cases(60)):
        rng = random.Random(seed)
        world = ThreadWorld(rng.randint(1, 4))
        values = [random_payload(rng) for _ in range(world.size)]
        gathered = world.run(lambda rank: _all_gather_object(world, values[rank]))
        for rank, got in enumerate(gathered):
            assert len(got) == world.size, (seed, rank)
            for source, value in enumerate(values):
                assert same(got[source], value), (seed, rank, source, value, got[source])
        torch_tensor, _ = torch.distributed.distributed_c10d._object_to_tensor(values[0], "cpu", None)
        assert bytes(torch_tensor.tolist()) == pickle.dumps(values[0]), (seed, "not torch's wire format")


def test_broadcast_object_without_numpy_hands_the_source_value_to_every_rank(no_numpy):
    """GPU-126: the elastic regroup's ``broadcast_object_list`` decoded with
    ``.numpy()`` and raised at the moment a run was putting its model back
    together. From any source rank, every rank gets the source's value, bit
    for bit, and the source keeps its own object."""
    for seed in range(cases(60)):
        rng = random.Random(seed)
        world = ThreadWorld(rng.randint(1, 4))
        src = rng.randrange(world.size)
        value = random_payload(rng)
        got = world.run(lambda rank: _broadcast_object(world, value if rank == src else None, src))
        assert got[src] is value, seed
        for rank, received in enumerate(got):
            assert same(received, value), (seed, src, rank, value, received)


def test_wire_tensors_are_the_bytes_themselves_without_a_copy(no_numpy):
    """0.1.0 (d45e98f): replication received into ``torch.empty`` and read
    back with ``.numpy()``. ``_wire_buffer`` receives into memory Python owns,
    so a write into the tensor is a write into the bytes; ``_wire_tensor``
    sends a block without copying it. Both, for every size including empty."""
    for seed in range(cases(200)):
        rng = random.Random(seed)
        # Never empty: `torch.frombuffer` refuses a zero-length buffer, and
        # every caller sends or receives only when there is something to move.
        block = rng.randbytes(rng.choice([1, rng.randint(2, 4096)]))
        sent = _wire_tensor(block)
        assert sent.dtype == torch.uint8 and sent.numel() == len(block), seed
        assert bytes(sent.tolist()) == block, seed

        incoming = torch.tensor(list(rng.randbytes(rng.randint(1, 4096))), dtype=torch.uint8)
        received, backing = _wire_buffer(incoming.numel())
        assert len(backing) == incoming.numel(), seed
        received.copy_(incoming)  # what a recv does
        assert bytes(backing) == bytes(incoming.tolist()), (seed, "the tensor and its bytes are two buffers")


def random_loop(rng):
    names = rng.sample(["w", "b", "emb.weight", "head", "norm.bias", "z"], rng.randint(1, 4))
    outer = {name: random_tensor(rng, rng.choice([torch.float32, torch.bfloat16, torch.float16, torch.int64]))
             for name in names}
    buffers = {name: (random_tensor_like(rng, outer[name]) if rng.random() < 0.6 else None) for name in names}
    return SimpleNamespace(
        outer=outer,
        optimizer=SimpleNamespace(buffers=buffers),
        model_steps=rng.randint(0, 9),
        inner_steps=rng.randint(0, 9),
        pending_inner_steps=rng.randint(0, 3),
        round_number=rng.randint(0, 9),
    )


def random_tensor_like(rng, tensor):
    size = tensor.element_size() * tensor.numel()
    raw = torch.tensor([rng.randrange(256) for _ in range(size)], dtype=torch.uint8)
    return raw.view(tensor.dtype).reshape(tensor.shape)


def digest_oracle(loop):
    """What ``state_digest`` claims to tell apart, read independently: every
    entry's name, dtype, shape and bytes, a missing momentum being zeros."""
    entries = {}
    for name, value in loop.outer.items():
        entries["outer/" + name] = tensor_bytes(value)
        buffer = loop.optimizer.buffers.get(name)
        entries["momentum/" + name] = tensor_bytes(buffer if buffer is not None else torch.zeros_like(value))
    entries["steps"] = (loop.model_steps, loop.inner_steps, loop.pending_inner_steps, loop.round_number)
    return entries


def mutate(rng, loop):
    """Another loop, the same state or not: a copy, a non-contiguous copy, a
    momentum allocated as zeros, or one bit, one dtype, one shape, one counter
    changed - with -0.0 against 0.0 and NaN against NaN among the bits."""
    other = SimpleNamespace(
        outer={k: v.clone() for k, v in loop.outer.items()},
        optimizer=SimpleNamespace(buffers={k: (v.clone() if v is not None else None)
                                           for k, v in loop.optimizer.buffers.items()}),
        model_steps=loop.model_steps, inner_steps=loop.inner_steps,
        pending_inner_steps=loop.pending_inner_steps, round_number=loop.round_number,
    )
    name = rng.choice(sorted(other.outer))
    value = other.outer[name]
    how = rng.choice(["copy", "strided", "zeros", "bit", "sign_of_zero", "nan_payload", "dtype", "shape", "step"])
    if how == "strided" and value.dim() >= 1:
        wide = torch.stack([value, value], dim=-1)
        other.outer[name] = wide[..., 0]
    elif how == "zeros" and other.optimizer.buffers.get(name) is None:
        other.optimizer.buffers[name] = torch.zeros_like(value)
    elif how in ("bit", "sign_of_zero", "nan_payload") and value.numel():
        flat = flat_row(value)
        index = rng.randrange(flat.numel())
        if how == "bit":
            raw = flat.view(torch.uint8)
            byte = rng.randrange(raw.numel())
            raw[byte] ^= 1 << rng.randrange(8)
        elif value.is_floating_point():
            bits = flat.view({4: torch.int32, 2: torch.int16}[value.element_size()])
            sign = -(2 ** (8 * value.element_size() - 1))
            if how == "sign_of_zero":
                bits[index] = 0 if rng.random() < 0.5 else sign  # +0.0 or -0.0
            else:
                quiet = {torch.float32: 0x7FC00000, torch.bfloat16: 0x7FC0, torch.float16: 0x7E00}[value.dtype]
                bits[index] = quiet | rng.randint(0, 0x3F)
        other.outer[name] = flat.reshape(value.shape)
    elif how == "dtype" and value.element_size() in (2, 4, 8):
        partner = {torch.float32: torch.int32, torch.int64: torch.float64,
                   torch.bfloat16: torch.float16, torch.float16: torch.bfloat16}[value.dtype]
        other.outer[name] = value.contiguous().view(partner)
        other.optimizer.buffers[name] = None if other.optimizer.buffers.get(name) is None else \
            other.optimizer.buffers[name].contiguous().view(partner)
    elif how == "shape" and value.dim() != 1:
        other.outer[name] = value.reshape(-1)
        if other.optimizer.buffers.get(name) is not None:
            other.optimizer.buffers[name] = other.optimizer.buffers[name].reshape(-1)
    elif how == "step":
        setattr(other, rng.choice(["model_steps", "inner_steps", "pending_inner_steps", "round_number"]),
                rng.randint(0, 9))
    return other, how


def test_state_digest_is_equal_exactly_when_the_bits_are(no_numpy):
    """GPU-213 (a6604fe): ``state_digest`` read the bytes with ``.numpy()``,
    which raised on the free-threaded build and stopped the CI before the
    0.17.0 release. Two nodes whose digests agree skip downloading the state,
    so equal must mean bit for bit: ``-0.0`` is not ``0.0``, two NaNs with
    different payloads differ, the same bytes as another dtype or shape
    differ; and a momentum not allocated yet equals one allocated as zeros
    (GPU-443), and a non-contiguous copy equals the contiguous one."""
    for seed in range(cases(300)):
        rng = random.Random(seed)
        first = random_loop(rng)
        second, how = mutate(rng, first)
        equal_bits = digest_oracle(first) == digest_oracle(second)
        assert (state_digest(first) == state_digest(second)) == equal_bits, (seed, how, equal_bits)


# ─── placements and the reshard planner ────────────────────────────────────


class FakeShard:
    def __init__(self, dim):
        self.dim = dim


class FakeReplicate:
    def is_replicate(self):
        return True


class FakePartial:
    def __init__(self, op):
        self.reduce_op = op

    def is_partial(self):
        return True


class FakeStranger:
    def __repr__(self):
        return "Stranger()"


def random_placement(rng):
    choices = [
        lambda: FakeShard(rng.randint(0, 3)),
        FakeReplicate,
        lambda: FakePartial(rng.choice(["sum", "avg", None])),
        FakeStranger,
    ]
    try:
        from torch.distributed.tensor import Partial, Replicate, Shard

        choices += [lambda: Shard(rng.randint(0, 3)), Replicate, Partial]
    except ImportError:  # a torch without public placements: the fakes stand in
        pass
    return rng.choice(choices)()


def test_placements_decode_to_what_was_encoded_and_shard_dim_answers_or_refuses_by_name():
    """A placement is written as data, not as torch's repr, because resharding
    has to ask which dimension was split. What ``encode_placement`` writes
    comes back from ``decode_placements`` unchanged, through JSON too; and
    ``shard_dim`` gives the one sharded dimension, None for a replicated
    tensor, and refuses - with ``ReshardUnsupported``, never another error - a
    Partial, an unknown placement, or more than one shard."""
    import json

    for seed in range(cases(500)):
        rng = random.Random(seed)
        placements = [random_placement(rng) for _ in range(rng.randint(0, 3))]
        encoded = [encode_placement(p) for p in placements]
        assert decode_placements(encoded) == encoded, (seed, encoded)
        assert decode_placements(json.loads(json.dumps(encoded))) == encoded, (seed, encoded)
        assert decode_placements(tuple(encoded)) == encoded, (seed, encoded)

        kinds = [e["kind"] for e in encoded]
        shards = [e["dim"] for e in encoded if e["kind"] == "shard"]
        refuses = "partial" in kinds or "unknown" in kinds or len(shards) > 1
        if refuses:
            with pytest.raises(ReshardUnsupported, match="the tensor"):
                shard_dim(decode_placements(encoded), where="the tensor")
        else:
            assert shard_dim(decode_placements(encoded)) == (shards[0] if shards else None), (seed, encoded)


def random_junk(rng, depth=0):
    leaves = [
        lambda: None, lambda: rng.randint(-5, 5), lambda: rng.random(), lambda: "Shard(dim=0)",
        lambda: rng.choice(["shard", "replicate", "partial", "unknown", "Shard", ""]),
        lambda: rng.randbytes(3), lambda: float("nan"), lambda: True,
    ]
    if depth >= 2 or rng.random() < 0.3:
        return rng.choice(leaves)()
    form = rng.choice(["dict", "kind", "list"])
    if form == "list":
        return [random_junk(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    entry = {rng.choice(["kind", "dim", "op", "repr", "x"]): random_junk(rng, depth + 1)
             for _ in range(rng.randint(0, 3))}
    if form == "kind":
        entry["kind"] = rng.choice(["shard", "replicate", "partial", "unknown", "Shard", 3])
    return entry


def test_anything_a_checkpoint_holds_decodes_without_raising_and_shard_dim_only_refuses():
    """A checkpoint from before placements were data holds torch's repr
    strings; a damaged one holds anything. ``decode_placements`` never raises
    on it, gives one placement per entry with a known kind (a shard always with
    an integer dim), and ``shard_dim`` on the result either answers or raises
    ``ReshardUnsupported`` - so a resume refuses by the tensor's name instead
    of dying on a ``KeyError``."""
    for seed in range(cases(1000)):
        rng = random.Random(seed)
        saved = random_junk(rng) if rng.random() < 0.2 else [random_junk(rng) for _ in range(rng.randint(0, 4))]
        decoded = decode_placements(saved)
        expected = len(saved) if isinstance(saved, (list, tuple)) else 0
        assert len(decoded) == expected, (seed, saved, decoded)
        for entry, placement in zip(saved if expected else [], decoded):
            assert placement["kind"] in ("shard", "replicate", "partial", "unknown"), (seed, entry, placement)
            if placement["kind"] == "shard":
                assert type(placement["dim"]) is int, (seed, entry, placement)
            if not isinstance(entry, dict):
                assert placement["kind"] == "unknown", (seed, entry, placement)
        try:
            answer = shard_dim(decoded)
        except ReshardUnsupported:
            continue
        assert answer is None or type(answer) is int, (seed, saved, answer)


@pytest.mark.xfail(strict=True, reason=(
    "GPU-568 counterexample: decode_placements([{'kind': 'shard', 'dim': 2.5}]) is "
    "[{'kind': 'shard', 'dim': 2}] - int() truncates a dim encode_placement never writes "
    "(also 'dim': '1' and 'dim': True decode as shard dim 1) instead of unknown"))
def test_a_shard_whose_dim_encode_never_writes_decodes_to_unknown():
    """``encode_placement`` writes a shard's dim as an int. A dim that is not
    one - a float, a string, a bool - did not come from it, and the planner
    should refuse it by name rather than reshard along a dimension guessed by
    ``int()``."""
    for dim in (2.5, "1", True):
        assert decode_placements([{"kind": "shard", "dim": dim}])[0]["kind"] == "unknown", dim
    for seed in range(cases(200)):
        rng = random.Random(seed)
        dim = rng.choice([rng.random() * 4, str(rng.randint(0, 3)), rng.random() < 0.5])
        assert decode_placements([{"kind": "shard", "dim": dim}])[0]["kind"] == "unknown", (seed, dim)


def chunk_lengths(n, k):
    """How torch's ``Shard`` cuts ``n`` rows over ``k`` ranks: ``ceil(n / k)``
    each, the last short, the rest empty."""
    size = -(-n // k) if k else 0
    return [max(0, min(size, n - i * size)) for i in range(k)]


def test_a_reshard_reads_every_row_exactly_once_from_a_rank_that_holds_it():
    """Resuming ``k`` shards onto ``m`` ranks: every global row of the tensor
    is read exactly once, from the old rank whose shard holds it, into the
    position it has in its new shard; the pieces of each new shard tile it
    with no gap (``check_covered`` holds); and lengths that do not add up are
    refused rather than truncated or padded. Over torch's uneven cut and over
    arbitrary measured lengths, empty shards included."""
    for seed in range(cases(500)):
        rng = random.Random(seed)
        if rng.random() < 0.6:
            n = rng.randint(0, 60)
            old = chunk_lengths(n, rng.randint(1, 9))
            new = chunk_lengths(n, rng.randint(1, 9))
        else:
            old = [rng.randint(0, 6) for _ in range(rng.randint(1, 7))]
            n = sum(old)
            cuts = sorted(rng.randint(0, n) for _ in range(rng.randint(0, 6)))
            new = [b - a for a, b in zip([0] + cuts, cuts + [n])]
        case = dict(seed=seed, old=old, new=new)

        plan = plan_reshard(old, new)
        assert len(plan) == len(new), case
        old_at, new_at = offsets_from_lengths(old), offsets_from_lengths(new)
        reads = [0] * n
        for r, pieces in enumerate(plan):
            check_covered(pieces, new[r], where=str(case))
            for q, (src_lo, src_hi), (dst_lo, dst_hi) in pieces:
                assert 0 <= src_lo <= src_hi <= old[q], (case, r, q)
                assert src_hi - src_lo == dst_hi - dst_lo, (case, r, q)
                for offset in range(src_hi - src_lo):
                    row = old_at[q] + src_lo + offset
                    assert row == new_at[r] + dst_lo + offset, (case, r, q, "lands in the wrong place")
                    reads[row] += 1
        assert reads == [1] * n, (case, reads)

        if n:
            wrong = list(new)
            wrong[rng.randrange(len(wrong))] += rng.choice([-1, 1]) if wrong[0] or len(wrong) > 1 else 1
            if sum(wrong) != n and min(wrong) >= 0:
                with pytest.raises(ValueError, match="not of this tensor"):
                    plan_reshard(old, wrong)


class FakeMesh:
    def __init__(self, sizes):
        self.sizes = sizes

    def size(self, dim):
        return self.sizes[dim]


def test_the_global_shape_from_local_infers_is_right_exactly_when_the_split_is_even():
    """bfc2591: an older ``DTensor.from_local`` with no ``shape=`` infers the
    global shape as local x mesh size, which is wrong for an uneven split, and
    the rebuilt tensor carried a shape nobody asked for. The fallback is only
    taken after checking the inference; for that check to be safe it has to
    reach the same verdict on every rank - right on all of them exactly when
    the sharded dimension divides evenly, wrong on all of them otherwise -
    or some ranks would raise while others wait inside a collective."""
    for seed in range(cases(500)):
        rng = random.Random(seed)
        ndim = rng.randint(1, 3)
        global_shape = [rng.randint(0, 20) for _ in range(ndim)]
        dim = rng.randrange(ndim)
        ranks = rng.randint(1, 8)
        before, after = rng.randint(0, 1), rng.randint(0, 1)
        placements = [FakeReplicate()] * before + [FakeShard(dim)] + [FakeReplicate()] * after
        mesh = FakeMesh([1] * before + [ranks] + [1] * after)
        verdicts = []
        for local_rows in chunk_lengths(global_shape[dim], ranks):
            local = list(global_shape)
            local[dim] = local_rows
            verdicts.append(_inferred_global_shape(tuple(local), placements, mesh) == tuple(global_shape))
        even = global_shape[dim] % ranks == 0
        assert verdicts == [even] * ranks, (seed, global_shape, dim, ranks, verdicts)


# ─── config (034f986, GPU-118) ─────────────────────────────────────────────


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """No ``RAVEX_*`` from the shell, and no ``ravex.yaml`` found by walking up."""
    for name in list(os.environ):
        if name.startswith("RAVEX_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("RAVEX_CONFIG", str(tmp_path / "absent.yaml"))
    return tmp_path


STORAGE_FIELDS = ["type", "path", "bucket", "prefix", "endpoint", "region", "path_style"]


def random_storage(rng):
    roll = rng.random()
    if roll < 0.1:
        return rng.choice(["./ckpt", 5, ["path"], True])
    if roll < 0.2:
        return StorageConfig(path="./given")
    section = {}
    for _ in range(rng.randint(0, 5)):
        if rng.random() < 0.7:
            key = rng.choice(STORAGE_FIELDS)
            section[key] = {"type": rng.choice(["local", "s3", "r2", "LOCAL"]), "path_style": rng.random() < 0.5,
                            "path": rng.choice(["./a", "/b", 7])}.get(key, rng.choice(["x", "eu-west-1", None]))
        else:
            section[rng.choice(["is_remote", "resolve_credentials", "pth", "access_key", "Bucket"])] = "x"
    return section


def storage_problem_names(problems, key):
    return any(repr(key) in problem for problem in problems)


def test_a_storage_section_always_leaves_a_storageconfig_and_names_every_unknown_key(clean_env):
    """034f986: the decorator's ``storage={...}`` replaced the dataclass with
    the dict (the crash came frames later, from ``_normalize``), and the file's
    section dropped unknown keys through ``hasattr`` - which also let
    ``is_remote``, a property with no setter, through to an ``AttributeError``.

    Through a file, a mapping or the decorator, whatever the section holds:
    the result is a ``RavexConfig`` with a ``StorageConfig``; every unknown
    key is recorded in ``problems`` (file) or raised as a ``TypeError`` naming
    it (decorator); and applying the same section twice is applying it once.
    """
    import yaml

    for seed in range(cases(200)):
        rng = random.Random(seed)
        storage = random_storage(rng)
        case = dict(seed=seed, storage=storage)
        unknown = [k for k in storage if k not in STORAGE_FIELDS] if isinstance(storage, dict) else []

        once = RavexConfig()
        once._apply_mapping({"storage": copy.deepcopy(storage)})
        once._normalize()
        assert isinstance(once, RavexConfig) and isinstance(once.storage, StorageConfig), case
        for key in unknown:
            assert storage_problem_names(once.problems, key), (case, key, once.problems)
        if not isinstance(storage, (dict, StorageConfig)):
            assert any("not a storage section" in p for p in once.problems), case

        twice = RavexConfig()
        twice._apply_mapping({"storage": copy.deepcopy(storage)})
        twice._apply_mapping({"storage": copy.deepcopy(storage)})
        twice._normalize()
        assert twice.storage == once.storage and set(twice.problems) == set(once.problems), case

        decorator = RavexConfig()
        if unknown or not isinstance(storage, (dict, StorageConfig)):
            with pytest.raises(TypeError) as refused:
                decorator.apply_storage(copy.deepcopy(storage), strict=True)
            assert not unknown or repr(unknown[0]) in str(refused.value), (case, str(refused.value))
        else:
            decorator.apply_storage(copy.deepcopy(storage), strict=True)
            decorator._normalize()
            assert decorator.storage == once.storage, case

        if isinstance(storage, StorageConfig):
            continue
        (clean_env / "ravex.yaml").write_text(yaml.safe_dump({"storage": storage}), encoding="utf-8")
        os.environ["RAVEX_CONFIG"] = str(clean_env / "ravex.yaml")
        try:
            loaded = RavexConfig.load()
        finally:
            os.environ["RAVEX_CONFIG"] = str(clean_env / "absent.yaml")
        assert isinstance(loaded.storage, StorageConfig) and loaded.storage == once.storage, case
        for key in unknown:
            assert storage_problem_names(loaded.problems, key), (case, key, loaded.problems)


NUMERIC = ["checkpoint_every", "full_every", "keep_last", "compression_level", "replicate_every",
           "emergency_timeout", "outer_inner_steps", "outer_min_rounds", "metrics_every", "histograms_every"]
BOOLEAN = ["enabled", "resume", "delta", "async_save", "track_rng", "outer_loop", "outer_overlap", "metrics"]
NAMES = ["backend", "compression", "log_level"]
ONE_OF = {
    "sharded_checkpoints": ("gather", "per_rank"),
    "replication_transport": ("auto", "sockets", "collectives"),
    "agreement_transport": ("auto", "store", "collectives"),
    "emergency_transport": ("auto", "store", "collectives"),
    "outer_combine": ("mean", "normalized", "step_weighted"),
}


def random_option(rng, key):
    """A value for ``key`` and whether it is one the option can take as it is."""
    if key in NUMERIC:
        return rng.choice([(rng.randint(1, 50), True), ("x", False), (None, False), ([1], False),
                           (2.5, False), (float("nan"), False)])
    if key in BOOLEAN:
        return rng.choice([(True, True), (False, True), ("maybe", False), (3, False), (None, False)])
    if key in NAMES:
        return rng.choice([("zstd", True), (5, False), (None, False), (["x"], False)])
    if key in ONE_OF:
        return rng.choice([(rng.choice(ONE_OF[key]), True), ("bogus", False), (7, False)])
    if key == "outer_save_dtype":
        return rng.choice([("bf16", True), ("fp8_block", True), ("none", True), (None, True),
                           ("fp7", False), (5, False), ("float9", False)])
    if key == "save_dtype":
        return rng.choice([("bf16", True), ({"model": "fp16", "optim/*": "bf16"}, True),
                           ("fp7", False), ({"weights": "bf16"}, False), ({"model": "fp7"}, False), (5, False)])
    if key == "outer_network_share":
        return rng.choice([(0.3, True), (None, True), (1.5, False), (-0.2, False), ("x", False),
                           (float("nan"), False)])
    if key == "preemption_notice":
        return rng.choice([(5.0, True), (None, True), (-1, False), (0, False), ("x", False)])
    if key in ("outer_momentum_warmup",):
        return rng.choice([(0, True), (3, True), (-1, False), ("x", False)])
    if key in ("system_metrics_every", "metrics_chunk_every"):
        return rng.choice([(10.0, True), (-1, False), ("x", False)])
    if key == "outer_job":
        return rng.choice([("run-1", True), ("a b", False), ("", False), ("x/y", False)])
    raise AssertionError(key)


VALIDATED = NUMERIC + BOOLEAN + NAMES + list(ONE_OF) + [
    "outer_save_dtype", "save_dtype", "outer_network_share", "preemption_notice",
    "outer_momentum_warmup", "system_metrics_every", "metrics_chunk_every", "outer_job"]


def valid_after_load(config, key):
    """Whether what ``key`` holds after loading is a value it can run with."""
    value = getattr(config, key)
    if key in NUMERIC:
        return type(value) is int
    if key in BOOLEAN:
        return type(value) is bool
    if key in NAMES:
        return isinstance(value, str)
    if key in ONE_OF:
        return value in ONE_OF[key]
    if key == "outer_save_dtype":
        return value is None or value in _SAVE_DTYPES or value in _OUTER_BLOCK_FORMATS
    if key == "save_dtype":
        return value is None or value in _SAVE_DTYPES or (isinstance(value, dict) and all(
            v in _SAVE_DTYPES for v in value.values()))
    if key == "outer_network_share":
        return value is None or 0.0 < value < 1.0 or (value == 0.0 and config.outer_overlap)
    if key == "preemption_notice":
        return value is None or value > 0
    if key == "outer_momentum_warmup":
        return type(value) is int and value >= 0
    if key in ("system_metrics_every", "metrics_chunk_every"):
        return isinstance(value, float) and value >= 0
    if key == "outer_job":
        return isinstance(value, str) and bool(value)
    raise AssertionError(key)


def names_key(problems, key):
    """A problem about ``key`` itself, not one whose name merely contains it
    (``save_dtype`` inside ``outer_save_dtype``)."""
    pattern = re.compile(r"(^|[^a-z_])" + re.escape(key) + r"([=\[: ]|$)")
    return any(pattern.search(problem) for problem in problems)


def random_config_mapping(rng):
    mapping, invalid = {}, []
    for key in rng.sample(VALIDATED, rng.randint(1, 8)):
        value, ok = random_option(rng, key)
        mapping[key] = value
        if not ok:
            invalid.append(key)
    return mapping, invalid


def test_a_config_file_with_unusable_values_loads_and_names_each_one(clean_env):
    """GPU-118: an ``outer_save_dtype`` Moonclip cannot store used to surface
    inside the ``except`` that gives up on the outer loop. Every option that is
    checked at load is checked for every value: after loading, each holds a
    value it can run with, and each value that could not be taken as it was
    left a problem that names its key - so a typo is a log line at start, not
    a run that silently trained without what it asked for. Loading twice in a
    row (the decorator normalises what ``load`` already normalised) is a fixed
    point."""
    import yaml

    for seed in range(cases(200)):
        rng = random.Random(seed)
        mapping, invalid = random_config_mapping(rng)
        case = dict(seed=seed, mapping=mapping, invalid=invalid)

        if rng.random() < 0.3:
            (clean_env / "ravex.yaml").write_text(yaml.safe_dump(mapping), encoding="utf-8")
            os.environ["RAVEX_CONFIG"] = str(clean_env / "ravex.yaml")
            try:
                config = RavexConfig.load()
            finally:
                os.environ["RAVEX_CONFIG"] = str(clean_env / "absent.yaml")
        else:
            config = RavexConfig()
            config._apply_mapping(copy.deepcopy(mapping))
            config._normalize()

        assert isinstance(config.storage, StorageConfig), case
        for key in mapping:
            assert valid_after_load(config, key), (case, key, getattr(config, key))
        for key in invalid:
            assert names_key(config.problems, key), (case, key, config.problems)

        fields_before = {k: v for k, v in vars(config).items() if k != "problems"}
        config._normalize()
        assert {k: v for k, v in vars(config).items() if k != "problems"} == fields_before, case


@pytest.mark.xfail(strict=True, reason=(
    "GPU-568 counterexamples: a ravex.yaml with `checkpoint_every: .inf` raises OverflowError "
    "from _as_int at load (also max_steps, resume_step), and `outer_round_seconds: x` or "
    "`outer_min_nodes: x` raise TypeError from _normalize's comparisons - a config file stops the run"))
def test_no_value_in_a_config_file_stops_the_run(clean_env):
    """A config file must never stop a training run: an unusable value is
    replaced and recorded, which is what ``_coerce`` exists for. Over every
    field and junk of every type, loading never raises."""
    counterexamples = [{"checkpoint_every": float("inf")}, {"outer_round_seconds": "x"}, {"outer_min_nodes": "x"}]
    junk = [float("inf"), float("-inf"), float("nan"), "x", None, [1], {"a": 1}, -1, 2.5, True]
    names = [f for f in vars(RavexConfig()) if f not in ("storage", "problems", "source", "declared_save_dtype")]
    mappings = counterexamples + [
        {key: random.Random(seed).choice(junk) for key in random.Random(seed).sample(names, 3)}
        for seed in range(cases(200))
    ]
    for mapping in mappings:
        config = RavexConfig()
        try:
            config._apply_mapping(copy.deepcopy(mapping))
            config._normalize()
        except Exception as exc:
            raise AssertionError((mapping, exc)) from exc


@pytest.mark.xfail(strict=True, reason=(
    "GPU-568 counterexample: ravex.yaml with `checkpoint_evry: 5` (a typo of a top-level "
    "option) leaves problems == [] - _apply_mapping drops unknown top-level keys silently, "
    "while unknown storage keys and the decorator's unknown options are named"))
def test_an_unknown_top_level_key_in_a_config_file_is_recorded(clean_env):
    for seed in range(cases(50)):
        rng = random.Random(seed)
        key = rng.choice(["checkpoint_evry", "keep_lst", "storage_path", "outer_loops", "Resume"])
        config = RavexConfig()
        config._apply_mapping({key: rng.randint(1, 9)})
        config._normalize()
        assert any(key in problem for problem in config.problems), (seed, key, config.problems)


def _env_names():
    """Every ``RAVEX_*`` variable ``_apply_env`` reads, from its own source, so
    a variable added later is covered without editing this file."""
    return re.findall(r'get\("([A-Z_]+)"\)', inspect.getsource(RavexConfig._apply_env))


def test_any_ravex_environment_loads_to_a_usable_config(clean_env, monkeypatch):
    """The platform sets ``RAVEX_*`` for every node, and a value it got wrong
    must not stop the run either. Any mix of the variables ``_apply_env``
    reads, with any text, loads to a ``RavexConfig`` with a ``StorageConfig``
    whose validated options hold values they can run with."""
    names = _env_names()
    assert len(names) > 50, "the variables are read some other way now; update _env_names"
    texts = ["x", "", " ", "nan", "inf", "-inf", "-1", "0", "1", "1e9", "true", "off", "bf16", "fp7", "a b", "0.5"]
    for seed in range(cases(200)):
        rng = random.Random(seed)
        chosen = {name: rng.choice(texts) for name in rng.sample(names, rng.randint(1, 12))}
        for name, text in chosen.items():
            monkeypatch.setenv("RAVEX_" + name, text)
        try:
            config = RavexConfig.load()
        except Exception as exc:
            raise AssertionError((seed, chosen, exc)) from exc
        finally:
            for name in chosen:
                monkeypatch.delenv("RAVEX_" + name)
        assert isinstance(config.storage, StorageConfig), (seed, chosen)
        for key in VALIDATED:
            assert valid_after_load(config, key), (seed, chosen, key, getattr(config, key))


@pytest.mark.xfail(strict=True, reason=(
    "GPU-568 counterexample: RAVEX_CHECKPOINT_EVERY=x loads with checkpoint_every=100 and "
    "problems == [] - _apply_env parses with _as_int(value, current), which keeps the old value "
    "without saying so; the same for every numeric and boolean RAVEX_* variable"))
def test_an_unusable_ravex_variable_is_named_in_problems(clean_env, monkeypatch):
    for seed in range(cases(50)):
        rng = random.Random(seed)
        name = rng.choice(["CHECKPOINT_EVERY", "KEEP_LAST", "FULL_EVERY", "RESUME", "DELTA"])
        monkeypatch.setenv("RAVEX_" + name, rng.choice(["x", "maybe", "1.5.2"]))
        config = RavexConfig.load()
        monkeypatch.delenv("RAVEX_" + name)
        assert names_key(config.problems, name.lower()), (seed, name, config.problems)
