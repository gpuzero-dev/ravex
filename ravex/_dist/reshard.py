"""Resuming a per-rank checkpoint onto a different number of ranks.

Per-rank checkpointing writes each rank's own slice of every tensor and
nothing else, which is what keeps a checkpoint off any single rank's memory
budget. The price, until now, was that the slices only line up with the
topology that wrote them: resume eight shards onto four ranks and the first
tensor raises *saved shard is (384, 4096), this rank holds (512, 4096)*.

This module is the arithmetic that makes them line up. It is deliberately
**pure**: no torch, no process group, no I/O. Everything here is integers and
plain dicts, so the part with no excuse for being under-tested can be tested
exhaustively over every ``N -> M`` pair in a range rather than on the one pair
a GPU box happens to have.

Two ideas carry the whole file.

**Offsets are measured, not derived.** The obvious approach is to reproduce
torch's chunking rule and work out where each shard begins. Don't: the rule
has an uneven-tail case that :func:`ravex._dist.collectives._rebuild_dtensor`
already carries a comment about, and a second implementation of it would drift
from the first in silence. Both sides can be *observed* instead — the old
lengths are the shapes of the tensors that were saved, the new lengths are the
shapes the live model is holding — and the plan is then a matter of adding up
what torch already decided.

**A hole is worse than a failure.** If some old shard cannot be read, the
tempting move is to carry on with the ones that can. That produces a tensor
with a band of uninitialised rows: every individual shard valid, the whole
thing wrong, and nothing downstream able to notice. It is the same failure
GPU-59 and GPU-79 were about, and :func:`plan_reshard` raises rather than
reintroduce it through this door.

**Python, Rust, Python.** From 0.1.0 to 0.7.8 this arithmetic lived in
``src/reshard.rs`` and reached here through ``ravex._core``; GPU-267 brought it
back, and Ravex has no compiled core any more. It is this file, as it stood
before the port, because the port was held to the same tests unchanged -
``tests/unit/test_dist_reshard.py`` and ``test_dist_reshard_locality.py`` were
the oracle in both directions. What it cost to have it compiled - a toolchain
in every build and a wheel per platform - bought nothing a resume could feel:
a plan is integers, computed once.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


#: What a placement dict looks like once decoded: ``kind`` is one of
#: ``shard``, ``replicate``, ``partial`` or ``unknown``, and ``dim`` is present
#: exactly when ``kind`` is ``shard``.
Placement = Dict[str, Any]


def encode_placement(placement: Any) -> Placement:
    """One DTensor placement as plain data.

    What used to be written here was ``str(placement)`` — ``"Shard(dim=0)"`` —
    which reads well in a dump and badly everywhere else. The only way back
    from it is a parser, and a parser for torch's ``repr`` is a dependency on a
    string nobody promised to keep stable. Resharding has to *ask* which
    dimension a tensor was split along, so from now on the answer is written
    down as an answer.

    Duck-typed on purpose: this takes a torch object but imports no torch, so
    the encoding lives beside the planner that consumes it rather than inside
    the module that happens to hold a DTensor.

    ``Partial`` is named rather than folded in with ``Replicate``. A partial
    value is a term waiting to be summed, not a copy of the whole — treating
    one as the other would produce a tensor that is quietly a fraction of what
    it should be, which is exactly the class of error this file exists to
    avoid.
    """
    dim = getattr(placement, "dim", None)
    if dim is not None:
        return {"kind": "shard", "dim": int(dim)}

    if _asks_yes(placement, "is_replicate"):
        return {"kind": "replicate"}

    if _asks_yes(placement, "is_partial"):
        op = getattr(placement, "reduce_op", None)
        return {"kind": "partial", "op": str(op) if op is not None else "sum"}

    # Neither a shard nor anything this torch will admit to. Carrying the repr
    # keeps the checkpoint self-describing: a reshard refuses it by name
    # instead of refusing it as "something".
    return {"kind": "unknown", "repr": str(placement)}


def _asks_yes(placement: Any, question: str) -> bool:
    """``placement.is_replicate()`` and friends, tolerating their absence."""
    method = getattr(placement, question, None)
    if method is None:
        return False
    try:
        return bool(method())
    except Exception:  # pragma: no cover - a placement type with a hostile API
        return False


def decode_placements(saved: Any) -> List[Placement]:
    """The placement list of a saved shard, as :func:`encode_placement` wrote it.

    Anything else - torch's ``repr`` strings, which checkpoints held before
    placements were data, included: no backward compatibility since
    2026-11-11 - comes back as ``unknown`` rather than raising. The caller that
    cares - :func:`shard_dim` - refuses on it with a message that can name the
    tensor; raising here would only be able to name the string.
    """
    if not isinstance(saved, (list, tuple)):
        return []

    decoded: List[Placement] = []
    for entry in saved:
        if isinstance(entry, dict):
            kind = entry.get("kind")
            if kind == "shard":
                # An int and nothing else: `encode_placement` writes no other,
                # and `int()` turned 2.5, "1" and True into a dimension to
                # reshard along (GPU-568).
                if type(entry.get("dim")) is int:
                    decoded.append({"kind": "shard", "dim": entry["dim"]})
                else:
                    decoded.append({"kind": "unknown", "repr": repr(entry)})
                continue
            if kind in ("replicate", "partial", "unknown"):
                decoded.append(dict(entry))
                continue
            decoded.append({"kind": "unknown", "repr": repr(entry)})
            continue

        decoded.append({"kind": "unknown", "repr": str(entry)})
    return decoded


def shard_dim(placements: Sequence[Placement], where: str = "a tensor") -> Optional[int]:
    """The single dimension this tensor is split along, or None if it is not.

    ``None`` means every rank holds the same bytes — a ``Replicate`` on a 1-D
    mesh — and resharding one is copying rank 0's, which is why it is a normal
    answer rather than an error.

    Everything else in scope is a 1-D mesh with exactly one ``Shard``. A 2-D
    mesh — FSDP crossed with tensor parallel — makes the plan a cartesian
    problem rather than an interval one, and refusing it by name costs one
    check and saves a category of wrong answers. Widening later is additive:
    nothing written here has to change for a 2-D planner to be added beside it.
    """
    shards = [p for p in placements if p.get("kind") == "shard"]

    for placement in placements:
        if placement.get("kind") == "partial":
            raise ReshardUnsupported(
                "%s is stored as a Partial value, which is a term waiting to be "
                "summed rather than a piece of the tensor. Resharding one would "
                "have to know what reduction is pending; it does not." % where
            )
        if placement.get("kind") == "unknown":
            raise ReshardUnsupported(
                "%s carries a placement this version does not understand (%s)"
                % (where, placement.get("repr", "?"))
            )

    if not shards:
        return None
    if len(shards) > 1:
        raise ReshardUnsupported(
            "%s is sharded over %d mesh dimensions. Resharding covers a 1-D "
            "mesh — FSDP — where a shard is an interval; a 2-D mesh is a "
            "different problem and is not attempted." % (where, len(shards))
        )
    return int(shards[0]["dim"])


class ReshardUnsupported(Exception):
    """A checkpoint this planner will not attempt to reshape.

    Separate from ``ValueError`` so the resume path can tell "I refuse, and
    here is why" apart from "something went wrong". The first is a reason to
    fall back to starting from scratch with a message a user can act on; the
    second is a bug.
    """


def offsets_from_lengths(lengths: Sequence[int]) -> List[int]:
    """Running sum, with the leading zero: ``[3, 3, 2] -> [0, 3, 6, 8]``.

    Shard *q* covers global rows ``[offsets[q], offsets[q + 1])``. Keeping the
    fence-post form means both ends of every interval come out of the same list
    and there is no ``+ 1`` to get wrong at a call site.
    """
    running = [0]
    for length in lengths:
        running.append(running[-1] + int(length))
    return running


#: One piece of a new shard: which old rank holds it, the half-open interval
#: to take out of that rank's shard, and where it lands in the new one. The
#: destination is carried rather than implied so the caller can assert on it
#: instead of trusting the order it iterates in.
Piece = Tuple[int, Tuple[int, int], Tuple[int, int]]


def plan_reshard(
    old_lengths: Sequence[int], new_lengths: Sequence[int]
) -> List[List[Piece]]:
    """How to build each new shard out of the old ones.

    Returns one list of :data:`Piece` per new rank, in order, covering that
    rank's shard from its first row to its last with no gap and no overlap.

    Both arguments are *measurements*: ``old_lengths[q]`` is the extent of the
    shard rank *q* actually saved, ``new_lengths[r]`` the extent rank *r* is
    holding now. The two must sum to the same global extent — if they do not,
    the checkpoint is not of this tensor, and continuing would silently
    truncate or pad it.

    The general case is not a rearrangement of whole shards. Going from four
    ranks to three, no new shard equals any old one: each is stitched from two,
    and one old shard feeds two new ones. Boundaries coincide only on an exact
    halving or doubling — which is why an 8 -> 4 test passes while the general
    mechanism stays unwritten, and why the test for this is exhaustive.
    """
    old_total = sum(int(n) for n in old_lengths)
    new_total = sum(int(n) for n in new_lengths)
    if old_total != new_total:
        raise ValueError(
            "the saved shards add up to %d along the sharded dimension and the "
            "live ones to %d: this checkpoint is not of this tensor"
            % (old_total, new_total)
        )

    old_at = offsets_from_lengths(old_lengths)
    new_at = offsets_from_lengths(new_lengths)

    plan: List[List[Piece]] = []
    for r in range(len(new_lengths)):
        lo, hi = new_at[r], new_at[r + 1]
        pieces: List[Piece] = []
        for q in range(len(old_lengths)):
            a, b = old_at[q], old_at[q + 1]
            if b <= lo or a >= hi:
                continue
            start, stop = max(lo, a), min(hi, b)
            pieces.append((q, (start - a, stop - a), (start - lo, stop - lo)))
        plan.append(pieces)
    return plan


def sources_needed(plan: Iterable[Sequence[Piece]]) -> "set[int]":
    """Which old ranks a plan reads from at all.

    The reachability question is asked against this rather than against
    ``range(old_world)``: on a shrink each new rank needs at most
    ``ceil(N / M) + 1`` old shards, and demanding every store be readable when
    only some are wanted would refuse resumes that are perfectly possible.
    """
    return {piece[0] for pieces in plan for piece in pieces}


def check_covered(pieces: Sequence[Piece], length: int, where: str) -> None:
    """Assert that the pieces tile ``[0, length)`` exactly. Cheap, and load-bearing.

    :func:`plan_reshard` cannot produce a gap — it walks every old interval
    that overlaps — so this never fires on its output. It exists because the
    thing it is guarding against is unobservable downstream: a shard assembled
    with a hole in it is the right shape, the right dtype, and wrong, and the
    run would train on it for hours before anything looked odd.
    """
    covered = 0
    for _, _, (start, stop) in pieces:
        if start != covered:
            raise ValueError(
                "%s: the pieces of this shard do not join up — expected the next "
                "one to start at %d, it starts at %d" % (where, covered, start)
            )
        covered = stop
    if covered != length:
        raise ValueError(
            "%s: the pieces cover %d of %d rows" % (where, covered, length)
        )


# ── where the shards are, not just what they are ────────────────────────────
#
# Everything above this line is about a tensor's shape and nothing else, which
# is what let it be tested exhaustively. The functions below add exactly one
# fact — *which machine can read which old store* — and stay pure for the same
# reason: the question "is moving these bytes affordable" has an arithmetic
# answer, and it should be available before any transport exists to answer it
# empirically.
#
# The map is deliberately "where a readable copy is" rather than "who wrote
# it". Those differ precisely in the case GPU-96 exists for: when the machine
# that wrote a store is gone, the shard survives as the copy a neighbour holds
# (GPU-76), and the neighbour is where it has to be fetched from. Feeding that
# neighbour's identity in as the home makes replica promotion the same problem
# as an ordinary cross-machine fetch, with no second code path to keep honest.

#: Which machine holds a readable copy of each old rank's store, and which
#: machine each new rank runs on. The identities are opaque and only ever
#: compared for equality — a hostname, an owner record, a node rank. Nothing
#: here assumes they are integers or that they are ordered.
Homes = Dict[int, Any]


def crossing_pieces(
    plan: Sequence[Sequence[Piece]], old_home: Homes, new_home: Homes
) -> List[List[Piece]]:
    """The subset of ``plan`` a transport would have to move, per new rank.

    Same indexing as :func:`plan_reshard`'s output, so the two can be zipped:
    entry *r* is the pieces new rank *r* cannot read from where it is standing.
    A rank with nothing to fetch gets an empty list rather than being dropped,
    because "this rank needs no help" and "this rank was not considered" are
    different answers and a caller iterating the result should not have to tell
    them apart by absence.

    An old rank with no entry in ``old_home`` raises rather than defaulting to
    remote or to local. Both defaults are wrong in a way that hides: assuming
    remote invents traffic that may not exist, and assuming local invents a
    store that is not there, which is the same family of silent-wrong-model
    failure the whole module is written against.
    """
    crossing: List[List[Piece]] = []
    for r, pieces in enumerate(plan):
        if r not in new_home:
            raise KeyError("no machine is recorded for new rank %d" % r)
        here = new_home[r]
        mine: List[Piece] = []
        for piece in pieces:
            q = piece[0]
            if q not in old_home:
                raise KeyError(
                    "no machine is recorded as holding old rank %d's store" % q
                )
            if old_home[q] != here:
                mine.append(piece)
        crossing.append(mine)
    return crossing


def crossing_rows(
    plan: Sequence[Sequence[Piece]], old_home: Homes, new_home: Homes
) -> Dict[Tuple[Any, Any], int]:
    """Rows that cross, keyed by ``(from machine, to machine)``. One tensor.

    Rows rather than bytes because this half is shape arithmetic and a row's
    width belongs to the caller — see :func:`crossing_bytes`, which is this
    function with the multiplication done.

    Directional on purpose. A shrink is not symmetric: the machines that keep
    running pull, the ones being emptied push, and a single total would hide a
    plan that asks one link to carry everything while another carries nothing.
    That imbalance is the measured finding of GPU-94's pre-staging — one sender
    serving joiners in sequence — and it is the shape of cost most likely to
    decide this question, so it is not summed away here.
    """
    volume: Dict[Tuple[Any, Any], int] = {}
    for r, pieces in enumerate(crossing_pieces(plan, old_home, new_home)):
        there = new_home[r]
        for q, (start, stop), _ in pieces:
            link = (old_home[q], there)
            volume[link] = volume.get(link, 0) + (stop - start)
    return volume


def crossing_bytes(
    tensors: Iterable[Tuple[Sequence[Sequence[Piece]], int]],
    old_home: Homes,
    new_home: Homes,
) -> Dict[Tuple[Any, Any], int]:
    """:func:`crossing_rows` summed over many tensors, in bytes.

    ``tensors`` yields ``(plan, row_bytes)`` — one plan per tensor, paired with
    what one row along *that* tensor's sharded dimension costs. The pairing is
    per tensor because it varies per tensor: a checkpoint's rows are a hidden
    dimension wide for one weight and a vocabulary wide for another, and a
    single average over the model is the kind of number that looks like a
    measurement and is not one.

    This is the numerator of the only question worth asking before writing the
    transport: at the rate the link between two machines actually carries
    bytes, how long does a given reshard take? A whole-store rate is easy to
    measure and easy to misread — most of a store may never need to move at
    all. What has to move is this.
    """
    total: Dict[Tuple[Any, Any], int] = {}
    for plan, row_bytes in tensors:
        for link, rows in crossing_rows(plan, old_home, new_home).items():
            total[link] = total.get(link, 0) + rows * int(row_bytes)
    return total


def contiguous_homes(world: int, machines: int) -> Homes:
    """Ranks dealt to machines in contiguous blocks: the usual ``torchrun`` shape.

    ``torchrun`` numbers ranks by node — node 0 takes the first
    ``LOCAL_WORLD_SIZE``, node 1 the next — so the old stores on one machine
    cover one contiguous interval of the global tensor, and so do the new
    shards of the ranks that run there.

    That is worth stating as its own function because of what it implies, which
    is not obvious and is easy to get backwards: **when both topologies are
    dealt this way and the machine boundaries land on the same rows, nothing
    crosses at all.** A shrink from eight ranks to four across two machines
    moves zero bytes if each machine keeps its own half. Traffic appears when
    the boundaries fail to line up — an odd split, machines with different GPU
    counts — or when a machine is gone and its half has to be read from the
    copies elsewhere. Sizing the transport off "a reshard moves the whole
    checkpoint" would be sizing it off a case that mostly does not happen.

    A remainder is spread over the first machines, one extra rank each, which
    is the same rule ``torchrun`` follows and is only reached on a job whose
    machines are not identical.
    """
    if machines <= 0:
        raise ValueError("a job runs on at least one machine, not %d" % machines)
    if world < machines:
        raise ValueError(
            "%d ranks cannot be dealt over %d machines: some machine would hold "
            "no rank, and a machine with no rank is not part of this job"
            % (world, machines)
        )

    base, extra = divmod(world, machines)
    homes: Homes = {}
    rank = 0
    for machine in range(machines):
        count = base + (1 if machine < extra else 0)
        for _ in range(count):
            homes[rank] = machine
            rank += 1
    return homes


def most_sources_held(plan: Sequence[Sequence[Piece]]) -> int:
    """The largest number of old shards any single new rank reads from.

    The memory ceiling of a reshard, expressed as a count: a rank holds the old
    shards it is stitching from, so this is what bounds its peak footprint. For
    a shrink from *N* ranks to *M* it should not exceed ``ceil(N / M) + 1``, and
    that bound is the reason the global tensor never materialises anywhere.

    Reported rather than asserted. The bound is a property of even splits, and
    a checkpoint whose shards are lopsided enough could exceed it honestly; a
    gate here would refuse a resume that is merely unusual, while a number lets
    the caller decide whether what it is looking at is unusual or wrong.
    """
    return max((len(pieces) for pieces in plan), default=0)


# ── N-D DeviceMesh resharding (2D FSDP2+TP, 3D HSDP+TP, ...) ───────────────
#
# Everything below is additive to the 1-D interval planner above and stays pure:
# integers, tuples, and dicts — no torch, no process group, no I/O.

Interval = Tuple[int, int]
Box = Tuple[Interval, ...]
BoxPiece = Tuple[int, Box, Box]


def shard_dims(
    placements: Sequence[Placement], where: str = "a tensor"
) -> List[Tuple[int, int]]:
    """Every ``(mesh_axis, tensor_dim)`` pair sharded across an N-D mesh.

    Refuses ``Partial`` and ``unknown`` placements with :class:`ReshardUnsupported`
    using the same rules as :func:`shard_dim`. An empty list means the tensor is
    replicated across every axis of the mesh.
    """
    pairs: List[Tuple[int, int]] = []
    for mesh_axis, placement in enumerate(placements):
        kind = placement.get("kind")
        if kind == "partial":
            raise ReshardUnsupported(
                "%s is stored as a Partial value, which is a term waiting to be "
                "summed rather than a piece of the tensor. Resharding one would "
                "have to know what reduction is pending; it does not." % where
            )
        if kind == "unknown":
            raise ReshardUnsupported(
                "%s carries a placement this version does not understand (%s)"
                % (where, placement.get("repr", "?"))
            )
        if kind == "shard":
            pairs.append((mesh_axis, int(placement["dim"])))
    return pairs


def mesh_coord_from_rank(rank: int, mesh_shape: Sequence[int]) -> Tuple[int, ...]:
    """Convert a flat row-major rank into N-D coordinates on ``mesh_shape``."""
    dims = [int(m) for m in mesh_shape]
    if not dims or any(m <= 0 for m in dims):
        raise ValueError("invalid mesh_shape %r: every dimension must be positive" % (dims,))
    total = math.prod(dims)
    if rank < 0 or rank >= total:
        raise ValueError("rank %d is outside mesh_shape %r (size %d)" % (rank, dims, total))
    coords = [0] * len(dims)
    rem = int(rank)
    for i in range(len(dims) - 1, -1, -1):
        rem, coords[i] = divmod(rem, dims[i])
    return tuple(coords)


def _resolve_mesh_shape(
    world: int,
    placements: Sequence[Placement],
    mesh_shape: Optional[Sequence[int]],
    where: str,
) -> Tuple[int, ...]:
    if len(placements) <= 1:
        if (
            mesh_shape is not None
            and len(mesh_shape) == 1
            and int(mesh_shape[0]) == world
        ):
            return (world,)
        return (world,)
    if mesh_shape is None:
        raise ReshardUnsupported(
            "%s has %d mesh placements but no mesh_shape was recorded"
            % (where, len(placements))
        )
    dims = tuple(int(m) for m in mesh_shape)
    if len(dims) != len(placements) or any(m <= 0 for m in dims) or math.prod(dims) != world:
        raise ReshardUnsupported(
            "%s mesh_shape %r does not match %d placement(s) and %d rank(s)"
            % (where, list(dims), len(placements), world)
        )
    return dims


def global_boxes(
    shapes: Sequence[Sequence[int]],
    placements: Sequence[Placement],
    mesh_shape: Optional[Sequence[int]] = None,
    mesh_coords: Optional[Sequence[Optional[Sequence[int]]]] = None,
    where: str = "a tensor",
) -> Tuple[Tuple[int, ...], List[Box]]:
    """Compute ``(global_shape, boxes)`` purely from measured per-rank shapes.

    Each box in ``boxes`` has one half-open ``(start, stop)`` interval per tensor
    dimension describing where that rank's local shard sits in the global tensor.
    Repeated ``Shard(d)`` placements along the same tensor dimension (such as
    FSDP2 + ColwiseParallel TP ``(Shard(0), Shard(0))``) are ordered outer to
    inner by mesh axis, matching PyTorch DTensor.
    """
    if not shapes:
        raise ValueError("%s: cannot plan with zero ranks" % where)
    sharded = shard_dims(placements, where)
    world = len(shapes)
    eff_mesh = _resolve_mesh_shape(world, placements, mesh_shape, where)

    norm_shapes = [tuple(int(s) for s in sh) for sh in shapes]
    ndim = len(norm_shapes[0])
    for r, sh in enumerate(norm_shapes):
        if len(sh) != ndim:
            raise ValueError(
                "%s: rank %d has %dD shard, rank 0 has %dD" % (where, r, len(sh), ndim)
            )
    for _, tensor_dim in sharded:
        if tensor_dim < 0 or tensor_dim >= ndim:
            raise ValueError(
                "%s: placement shards dim %d of a %dD tensor" % (where, tensor_dim, ndim)
            )

    coords: List[Tuple[int, ...]] = []
    # When a 1-D fixture splits a 1-rank tree across N stores, its saved
    # mesh_shape/mesh_coord still say [1]/[0] from the original single rank.
    stale_1d_mesh = len(placements) <= 1 and (
        mesh_shape is None or len(mesh_shape) != 1 or int(mesh_shape[0]) != world
    )
    for r in range(world):
        raw = (
            None
            if stale_1d_mesh
            else (mesh_coords[r] if mesh_coords is not None and r < len(mesh_coords) else None)
        )
        if raw is not None and len(raw) == len(eff_mesh):
            coord = tuple(int(c) for c in raw)
            if any(c < 0 or c >= m for c, m in zip(coord, eff_mesh)):
                raise ValueError(
                    "%s: rank %d coordinate %r outside mesh_shape %r"
                    % (where, r, coord, eff_mesh)
                )
            coords.append(coord)
        else:
            coords.append(mesh_coord_from_rank(r, eff_mesh))

    expected_coords = set(itertools.product(*(range(m) for m in eff_mesh)))
    if len(set(coords)) != world or set(coords) != expected_coords:
        raise ValueError(
            "%s: rank coordinates %r do not cover mesh_shape %r uniquely"
            % (where, coords, eff_mesh)
        )

    axes_by_dim: Dict[int, List[int]] = {}
    for mesh_axis, tensor_dim in sharded:
        axes_by_dim.setdefault(tensor_dim, []).append(mesh_axis)

    global_shape: List[int] = []
    per_rank_intervals: List[List[Interval]] = [[] for _ in range(world)]

    for d in range(ndim):
        if d not in axes_by_dim:
            extent = norm_shapes[0][d]
            for r in range(1, world):
                if norm_shapes[r][d] != extent:
                    raise ValueError(
                        "%s: dim %d is replicated, yet rank 0 has %d and rank %d has %d"
                        % (where, d, extent, r, norm_shapes[r][d])
                    )
            global_shape.append(extent)
            for r in range(world):
                per_rank_intervals[r].append((0, extent))
            continue

        axes = axes_by_dim[d]
        measured: Dict[Tuple[int, ...], int] = {}
        rank_keys: List[Tuple[int, ...]] = []
        for r in range(world):
            key = tuple(coords[r][a] for a in axes)
            rank_keys.append(key)
            val = norm_shapes[r][d]
            if key in measured and measured[key] != val:
                raise ValueError(
                    "%s: dim %d disagrees across replicas at coord %r (%d vs %d)"
                    % (where, d, key, measured[key], val)
                )
            measured[key] = val

        ordered_keys = list(itertools.product(*(range(eff_mesh[a]) for a in axes)))
        key_index = {k: i for i, k in enumerate(ordered_keys)}
        offsets = offsets_from_lengths([measured[k] for k in ordered_keys])
        global_shape.append(offsets[-1])
        for r in range(world):
            idx = key_index[rank_keys[r]]
            per_rank_intervals[r].append((offsets[idx], offsets[idx + 1]))

    boxes = [tuple(intervals) for intervals in per_rank_intervals]
    return tuple(global_shape), boxes


def plan_reshard_nd(
    old_shapes: Sequence[Sequence[int]],
    old_placements: Sequence[Placement],
    new_shapes: Sequence[Sequence[int]],
    new_placements: Sequence[Placement],
    *,
    old_mesh_shape: Optional[Sequence[int]] = None,
    new_mesh_shape: Optional[Sequence[int]] = None,
    old_mesh_coords: Optional[Sequence[Optional[Sequence[int]]]] = None,
    new_mesh_coords: Optional[Sequence[Optional[Sequence[int]]]] = None,
    where: str = "a tensor",
) -> List[List[BoxPiece]]:
    """Plan N-D shard stitching from any mesh/placement to any other.

    Supports 1-D, 2-D (FSDP2+TP), and 3-D (HSDP+TP) meshes, repeated shard dims
    such as ``(Shard(0), Shard(0))``, replicated axes, zero-length tail shards,
    and topology changes across different mesh dimensionalities. Replicated old
    boxes are deduplicated to the lowest rank holding each box so redundant
    stores are never read twice.
    """
    old_global, old_boxes = global_boxes(
        old_shapes, old_placements, old_mesh_shape, old_mesh_coords, where=where
    )
    new_global, new_boxes = global_boxes(
        new_shapes, new_placements, new_mesh_shape, new_mesh_coords, where=where
    )
    if old_global != new_global:
        raise ValueError(
            "%s: saved shards reconstruct global shape %s and live ones %s: "
            "this checkpoint is not of this tensor" % (where, old_global, new_global)
        )

    # Deduplicate replicated old boxes: pick the smallest rank holding each box.
    canonical_old: List[Tuple[int, Box]] = []
    seen_boxes: Dict[Box, int] = {}
    for q, box in enumerate(old_boxes):
        if any(lo == hi for lo, hi in box):
            continue
        if box not in seen_boxes:
            seen_boxes[box] = q
            canonical_old.append((q, box))

    plan: List[List[BoxPiece]] = []
    for new_box in new_boxes:
        if any(lo == hi for lo, hi in new_box):
            plan.append([])
            continue
        pieces: List[BoxPiece] = []
        for q, old_box in canonical_old:
            src_intervals: List[Interval] = []
            dst_intervals: List[Interval] = []
            overlaps = True
            for (new_lo, new_hi), (old_lo, old_hi) in zip(new_box, old_box):
                start = max(new_lo, old_lo)
                stop = min(new_hi, old_hi)
                if start >= stop:
                    overlaps = False
                    break
                src_intervals.append((start - old_lo, stop - old_lo))
                dst_intervals.append((start - new_lo, stop - new_lo))
            if overlaps:
                pieces.append((q, tuple(src_intervals), tuple(dst_intervals)))
        plan.append(pieces)
    return plan


def check_covered_nd(
    pieces: Sequence[BoxPiece], local_shape: Sequence[int], where: str
) -> None:
    """Assert that ``pieces`` tile ``[0, s_0) x ... x [0, s_{k-1})`` exactly."""
    shape = tuple(int(s) for s in local_shape)
    ndim = len(shape)
    target_volume = math.prod(shape) if shape else 1

    if target_volume == 0:
        if pieces:
            raise ValueError(
                "%s: expected no pieces for zero-volume shard %s, got %d"
                % (where, shape, len(pieces))
            )
        return

    total_volume = 0
    dst_boxes: List[Box] = []
    for _, _, dst in pieces:
        if len(dst) != ndim:
            raise ValueError(
                "%s: piece box %r does not match %dD shard %s" % (where, dst, ndim, shape)
            )
        vol = 1
        for d, (s, e) in enumerate(dst):
            if s < 0 or e <= s or e > shape[d]:
                raise ValueError(
                    "%s: piece interval (%d, %d) out of bounds for dim %d (size %d)"
                    % (where, s, e, d, shape[d])
                )
            vol *= e - s
        total_volume += vol
        dst_boxes.append(dst)

    for i in range(len(dst_boxes)):
        a = dst_boxes[i]
        for j in range(i + 1, len(dst_boxes)):
            b = dst_boxes[j]
            if all(max(a[d][0], b[d][0]) < min(a[d][1], b[d][1]) for d in range(ndim)):
                raise ValueError(
                    "%s: destination boxes %r and %r overlap" % (where, a, b)
                )

    if total_volume != target_volume:
        raise ValueError(
            "%s: pieces cover %d of %d elements for shard %s"
            % (where, total_volume, target_volume, shape)
        )


def sources_needed_nd(plan: Iterable[Sequence[BoxPiece]]) -> "set[int]":
    """Which old ranks an N-D reshard plan reads from."""
    return {piece[0] for pieces in plan for piece in pieces}
