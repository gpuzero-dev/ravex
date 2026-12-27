"""Who is in a round, when the answer can change while the run is going.

GPU-121, under GPU-113. ``ravex._dist.exchange`` already makes "a node dies and
the training does not stop" true, and it does it without asking anyone: the
list of reports is short and the round closes over whoever answered. The other
half of GPU-113's point 4 — *«un nodo si aggiunge: il training non si ferma»* —
cannot be done the same way, and the asymmetry is worth stating because it is
the whole reason this module exists.

**A departure is safe to notice late; an arrival is not.** A node that stops
answering costs the others one deadline each and nothing else: every node
averages over the reports it got, and a node that contributed nothing is
absent from everybody's list at once. A node that *starts* answering is the
opposite. If this node counts the newcomer's delta in round 7 and its peer
does not, the two apply different averages to the same parameters and from
then on they hold two models a fixed distance apart — the loss falls on both,
every round closes over everybody, and nothing raises. That is the same
failure ``exchange.adopt_outer_state`` exists to prevent, arriving through a
different door.

So the rule this module enforces is not "read the store and see who is there".
It is:

    **Membership is a pure function of the round number.**

A joiner writes one key, once, holding the round it will first contribute to,
and never changes it. Every member reads those keys at every round boundary
and computes the peer set for round R as "the base ranks, plus every announced
joiner whose ``admit_round`` is at most R". Two members that read the store at
completely different moments still compute the *same* set for the same round,
which is the property a store lookup on its own does not have.

**The margin, and when it is one.** A joiner observes a round number and adds
a margin, so there is a full round — seconds to minutes of wall clock, not
microseconds — between the key being on the store and the boundary of the
first round it affects. A member reads the announcements at a boundary before
it says who that round is over, so meeting one at the admit round's own
boundary is in time. So a joiner that saw round ``r`` the moment the members
wrote it down announces ``r + 1`` (:data:`JOIN_MARGIN_FRESH`, GPU-213): the
whole of round ``r`` is between its key and that boundary. One that may have
seen it late, or a run whose rounds are about a store round trip
(:data:`FRESH_ROUND_SECONDS`), announces ``r + 2`` (:data:`JOIN_MARGIN`), as
every join did until GPU-213, at the cost of a round idle. A joiner whose store
calls take a good part of a round - a node on another continent - adds the
rounds that go by while it reads and writes (GPU-643). Round numbers are in
lockstep by construction (``OuterLoop.abandon_round`` advances the counter
precisely so that a failed exchange does not desynchronise it, and the round
rendezvous in ``DeltaExchange`` makes a node ahead wait for one behind), so the
observed number means the same thing on every member.

**What is left: an announcement met too late.** A member could still see a join
key for the first time *after* the round it was supposed to take effect. What
that means depends on whether the joiner got in, and its mark
(:data:`SERVED_KEY`) says so.

Not in: nothing happened. A joiner publishes nothing until every live member
has acknowledged it, so no round was averaged with it. The member does not
acknowledge, the joiner asks again for a later round, and the run goes on. Until
GPU-643 the member stopped here, so one slow newcomer - a replacement on another
continent, with rounds of a couple of seconds - ended the run of the healthy
nodes it had come to help.

In: the others took this member for dead and have been averaging a different
set. There is no repair for that from here: the models have already parted. It
raises :class:`MembershipError`. Carrying on would be precisely the silent
two-model outcome above. It takes a store that failed this member at every
boundary since the announcement.

**Monotone, and that is what makes a late read harmless.** The key is written
once and never rewritten or deleted while the run is going, so a member that
reads late reads exactly what a member that read early read. The registry only
ever grows; a joiner that gives up does not take its key back, it simply never
publishes a report and costs the others one deadline, which is the departure
case and is already safe.

**A dead member does not keep joiners out (GPU-406).** A joiner waits for the
acknowledgement of the members still in the run, not of every one that
ever was: each member marks the rounds it writes the outer parameters down for
(:data:`SERVED_KEY`), and one that stopped marking them has stopped passing
round boundaries. Who contributes to a round is still decided on the store
and applied by everyone (GPU-140), so this changes only whom the joiner
waits for, never which set a round averages.

**Every member serves a joiner, not only the starting ones (GPU-408).** A
node that joined holds what the starting nodes hold from its admission round
on, so it writes the state down, marks and acknowledges like them. Without
that, each starting node lost for good narrowed the group that could take
anyone in, and a run whose starting nodes had all been replaced - where a long
run on preemptible machines ends up - could take nobody.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ravex")

#: One key per joining rank, holding the round it first contributes to.
JOIN_KEY = "ravex/gpu121/join/%d"

#: A candidate saying it exists, before it knows what round to ask for. It is
#: what makes members start republishing their outer parameters at all: nothing
#: is written for joiners on a run that has none.
WANTED_KEY = "ravex/gpu121/wanted/%d"

#: A candidate saying it is *still* there: a counter it rewrites while it joins
#: (GPU-263). Its own key and not a new value under :data:`WANTED_KEY`, because
#: that one is deleted when the join ends and a member reads this one with
#: ``get``, which on a key that has just gone blocks the round boundary until
#: the store times out. This one is never deleted, so ``check`` then ``get``
#: cannot race; a candidate that comes back does so under a new number.
BEAT_KEY = "ravex/gpu263/beat/%d"

#: The round each member last wrote its outer parameters down for. Every member
#: writes the same number at the same boundary — rounds are in lockstep — so
#: they overwrite each other with what they already agree on.
STATE_AT_KEY = "ravex/gpu121/state-at"

#: How long the members' last round took, in seconds, written beside
#: STATE_AT_KEY: a joiner needs the run's pace before it has seen two rounds
#: go by, since by then a slow run has passed its deadline (GPU-234).
PACE_KEY = "ravex/gpu234/round-seconds"

#: One member's acknowledgement that it has accepted one joiner, and at which
#: round. **This is what makes the protocol safe rather than merely likely.**
#: A joiner publishes its first report only once every member still in the
#: run has written one (:data:`SERVED_KEY` says which are); short of that
#: it stays silent, and a member that admitted it pays a deadline for a round
#: — which is the departure case, already safe — instead of averaging a
#: contributor its peer never saw.
ACK_KEY = "ravex/gpu121/ack/%d/%d"

#: The round a member last wrote the outer parameters down for a candidate,
#: one key per member (GPU-406). It is how a joiner tells a member still in
#: the run from one that has died without a word: a live member passes every
#: boundary and rewrites it while a candidate wants in, a dead one stopped
#: rewriting it the round it died. The joiner waits for the acknowledgement
#: of every member whose mark is at least the round it announced *from*, and
#: is refused for no other. It gives every member a moment to acknowledge
#: before it decides (GPU-568).
#:
#: A node that joined writes its first mark the moment it is in, for its
#: admission round (GPU-408). That is also what says it is a member at all:
#: an announced number with no mark is a candidate that never got in, and
#: :func:`run_members` leaves it out.
#:
#: **From the round announced from, so that a blip does not let the joiner go
#: ahead.** A member whose store calls fail at one boundary writes neither its
#: acknowledgement nor its mark there. With a margin of two rounds the mark of
#: the boundary before it still counts, and the joiner asks again for a later
#: round, the protocol's ordinary price. With a margin of one (GPU-213) there
#: is no boundary in between: a member that has not marked by the time the
#: moment above is over is not refused over.
#:
#: **What it does not save is the member.** A member takes an announcement in
#: time at any boundary up to the admit round's own; one whose store reads
#: fail at every one of them meets it after, and :meth:`Membership.refresh`
#: raises :class:`MembershipError` if the joiner got in without it. With the
#: fresh margin of one round (GPU-213) the admit round's boundary is the only one, as the boundary
#: before it was with two. It leaves and rejoins, as it did before this key
#: existed. That is a departure, which is safe - the round's set is decided on
#: the store - and not two models.
#:
#: **Why this does not make two nodes disagree about a round.** Who is
#: averaged in a round is not decided here at all since GPU-140: it is the set
#: one node proposes on the store and every node applies, recovering any
#: report it lacks. What the acknowledgement buys is that every member has
#: taken the joiner in before it contributes, so none of them first meets the
#: announcement too late (:meth:`Membership.refresh`). A member this key
#: wrongly leaves out therefore costs, at worst, that member's own
#: :class:`MembershipError` and a relaunch: a departure, which is safe.
#:
#: **What a dead member still costs.** One that died after marking the round
#: announced from, or a later one, counts as live. If it died before
#: acknowledging, the joiner asks again for a later round, by which its mark is too old. If it had
#: acknowledged, the joiner goes ahead, and the dead member is a dial when
#: the state is fetched: :func:`still_serving` lists the freshest marks first,
#: so it is dialled after every member that marked the admit round itself.
#:
#: **A node that reaches the store but not its peers** keeps marking and
#: acknowledging, so it counts as live here. That is right: it is in the run
#: as far as the store can tell, and the rounds decide without the reports
#: nobody could fetch (GPU-140), whoever the joiner waited for.
SERVED_KEY = "ravex/gpu406/served/%d"

#: A node number that has left the run on its own account, holding the round
#: it left at (GPU-142). Written once, never taken back: a node that comes back
#: comes back under a new number.
#:
#: **Why a departure can be declared at all now.** Membership used to have to
#: be identical on every node, because each node averaged whoever it reached
#: and two views of who was in meant two models. Since GPU-140 the round's set
#: is decided on the store, so views may differ without the averages doing so,
#: and the one place a departed number still mattered is the acknowledgement a
#: joiner waits for: a number that left will never give it.
LEFT_KEY = "ravex/gpu142/left/%d"

#: Rounds between a joiner observing the run and first contributing to it, at
#: most. Two leave a whole round for a key already on the store to be noticed
#: whenever the joiner observed it. It is not a tuning knob for throughput —
#: it is the width of the window this module is closing.
JOIN_MARGIN = 2

#: The margin when the joiner saw the round move the moment it moved
#: (GPU-213). A member reads announcements at each boundary *before* it says
#: who the round is over (:meth:`Membership.refresh`), so one that meets an
#: announcement at the boundary of the round it takes effect is in time. A
#: joiner that announces as soon as the members wrote round ``r`` down gives
#: them the whole of round ``r`` to have it on the store before boundary
#: ``r + 1``. A round of two seemed safer and cost a joiner a whole round
#: idle: on the benchmark against torchft, 15 s to contribute against its 7.
JOIN_MARGIN_FRESH = 1

#: The shortest round the fresh margin is used on, in seconds. Below it a
#: round is about a store round trip, and a joiner that hesitates a little
#: between seeing the round and writing its key - a starved machine, a
#: thread waiting for the interpreter - would be late for the boundary.
FRESH_ROUND_SECONDS = 1.0

#: How long a joiner waits, once its round has come, for acknowledgements
#: from live members that have not passed that boundary yet: a fraction of a
#: round, since the members pass a boundary within moments of each other
#: (the round's rendezvous), and the joiner's round waits for it meanwhile.
ACK_WAIT_SHARE = 0.25
ACK_WAIT_MAX = 30.0

#: Seconds between a candidate's heartbeats, and how long members keep writing
#: the outer parameters down for one they have stopped hearing from (GPU-263).
#:
#: The window used to be counted in rounds - :data:`JOIN_MARGIN` + 2 of them
#: from the moment the members first saw the candidate - while the candidate
#: lives in wall clock: it polls, sleeps, and on a starved machine waits for a
#: thread. Nothing ties the two. With rounds of a few milliseconds the four
#: were over before the candidate had read a single round, it announced one
#: the members were no longer writing state for, and it waited for that state
#: until its deadline while every member waited a gather deadline per round
#: for its reports. Counting the window in the candidate's own heartbeats ends
#: it when the candidate stops, whatever a round costs.
#:
#: The grace is generous because closing too early is the failure being fixed,
#: and closing late costs only snapshots - bounded, since ``publish_state``
#: keeps a few. A candidate that died mid-join costs at most this long plus a
#: round, which on real rounds of seconds to minutes is a round or two.
JOIN_BEAT = 1.0
JOIN_GRACE = 30.0

#: How many ranks past the launched world size are looked at for join keys.
#: Bounded because the scan happens at every round boundary and an unbounded
#: one would grow with nothing. A run that wants to more than double is asking
#: for a relaunch, not for a bigger number here.
JOIN_WINDOW = 16


class MembershipError(RuntimeError):
    """A membership change this node cannot apply without diverging.

    Its own class because the caller has to treat it differently from every
    other failure in a round: ``_close_outer_round`` swallows exceptions and
    carries on, which is right for a peer whose disk was full and wrong for
    this one. There is nothing to carry on *to* — the averages have already
    differed.
    """


def announce(store, rank: int, admit_round: int) -> None:
    """Say that ``rank`` will contribute from ``admit_round`` onwards.

    Written once by the joiner and never rewritten. Callers that retry a failed
    join announce under a *later* ``admit_round``, which is a new value on the
    same key and is the one case rewriting is correct — the old number is in
    the past by then, so no member can be applying it.
    """
    store.set(JOIN_KEY % rank, json.dumps(int(admit_round)).encode("utf-8"))


def announced(store, base_world: int, window: int = JOIN_WINDOW) -> Dict[int, int]:
    """Every announced joiner and the round it enters at.

    Ranks are looked for one at a time with ``check``, never ``get``: ``get``
    blocks until the key exists, which on a store that has no joiner is the
    round boundary waiting for something that will never be written.
    """
    found: Dict[int, int] = {}
    for rank in range(base_world, base_world + window):
        key = JOIN_KEY % rank
        try:
            if not store.check([key]):
                continue
            found[rank] = int(json.loads(store.get(key).decode("utf-8")))
        except Exception:
            # A store that cannot be read is not a membership decision. The
            # round goes on with the set this node already holds, which is the
            # set it computed from keys that are still there.
            break
    return found


def observe(store, base_world: int, window: int = JOIN_WINDOW) -> Optional[int]:
    """The highest ``admit_round`` already announced, or None.

    For a joiner **retrying**: the second announcement has to name a round
    later than the first, or a member still holding the first one sees no
    change and goes on waiting at a round the joiner has abandoned. Two
    different candidates naming the *same* round is not a problem and is not
    what this guards — ``combine`` divides by the contributions it got, so two
    arrivals in one round are two arrivals in one round.
    """
    seen = announced(store, base_world, window)
    return max(seen.values()) if seen else None


class Membership:
    """One node's view of who is in the run, evaluated per round.

    Holds the joiners it has accepted so that "have I seen this before" is
    answerable — which is what turns a key discovered too late into a raise
    instead of a silent divergence.
    """

    def __init__(self, store, rank: int, base_world: int,
                 window: int = JOIN_WINDOW,
                 ceiling: Optional[Callable[[], int]] = None,
                 clock: Callable[[], float] = time.monotonic):
        self.store = store
        self.rank = rank
        self.base_world = base_world
        self.window = window
        #: How many node numbers the rendezvous has handed out, when there is a
        #: rendezvous of Ravex's own to ask (GPU-129). See :meth:`span`.
        self.ceiling = ceiling
        self.accepted: Dict[int, int] = {}

        #: Joiners this node has already told the store it accepts. Kept so
        #: the acknowledgement is written once and not at every boundary for
        #: the rest of the run.
        self.acknowledged_joiners: set = set()

        #: Announcements met too late and not taken in, with the round each
        #: named, so each is logged once and not at every boundary (GPU-643).
        self.refused: Dict[int, int] = {}

        #: Base numbers that declared they left (GPU-142). Only ever grows, so
        #: a number seen here is never asked about again.
        self.departed: set = set()

        #: For each candidate, its last heartbeat seen and when this node saw
        #: it change, by this node's own clock - so no two machines' clocks are
        #: ever compared. A candidate that announces itself and then dies would
        #: otherwise cost every member a full model snapshot per round forever,
        #: and nothing would ever say why the run got slower.
        self.clock = clock
        self._beats: Dict[int, Optional[bytes]] = {}
        self._heard: Dict[int, float] = {}

        #: Candidates this node is writing state down for right now, so that
        #: opening and closing the window are each logged once.
        self._serving: set = set()

        #: The round this node last wrote its mark for (GPU-406), so a
        #: boundary writes it once.
        self.marked: Optional[int] = None

        #: The last boundary this node passed, (round, when), by its clock:
        #: what the run's pace is measured from (GPU-234).
        self._boundary: Optional[Tuple[int, float]] = None

    def pace(self, round_number: int) -> Optional[float]:
        """Seconds a round took, measured from this boundary and the last
        one; None at the first, or when the round did not move forward."""
        now = self.clock()
        before, self._boundary = self._boundary, (round_number, now)
        if before is None or round_number <= before[0]:
            return None
        return (now - before[1]) / (round_number - before[0])

    def span(self) -> int:
        """How many ranks past the base to look at for join keys.

        With a rendezvous of Ravex's own the answer is exact: nobody announces
        without having taken a number first, so the counter bounds every rank
        that could have. Without one it is the fixed :data:`JOIN_WINDOW`.

        The difference is more than a ceiling. The fixed window limited the
        joins a run could take **over its whole life** — a node that crashes
        and comes back takes a new number — and every rank looked at is a
        store round trip at every boundary, twice. On a link between
        continents a round trip is a sizeable fraction of a second, and the
        window was sixteen of them asking about nodes that do not exist.
        """
        if self.ceiling is None:
            return self.window
        try:
            return max(0, int(self.ceiling()) - self.base_world)
        except Exception:
            return self.window

    def take_in_joined(self) -> None:
        """For a node that has just joined: every announcement made so far counts.

        A member meets each join key at a boundary before the round it names,
        and :meth:`refresh` raises when it meets one too late. A node that has
        just joined cannot have met the earlier ones in time — it was not
        running — and does not need to have: :func:`join` handed it the outer
        parameters published for its own admission round, which already carry
        everything those earlier joiners contributed. So they are taken in as
        known, and from here this node meets later ones the way members do.
        """
        for peer, admit in announced(self.store, self.base_world, self.span()).items():
            if peer != self.rank:
                self.accepted[peer] = admit

    def wants_state(self, round_number: int) -> bool:
        """Whether somebody is waiting for the outer parameters right now.

        The window is opened by a candidate's ``wanted`` key and stays open
        while the candidate's heartbeat (:data:`BEAT_KEY`) keeps moving: it
        closes :data:`JOIN_GRACE` seconds after this node last saw it change.
        Not a number of rounds, because the candidate does not live in rounds
        - see :data:`JOIN_BEAT` for the failure that came from counting them.

        It also stays open through the round a candidate has announced, if
        this node accepted one: that is the round whose state the candidate
        will ask for, and a candidate merely slow between its announcement and
        its round would otherwise find nothing there and cost every member a
        gather deadline for a round it cannot take part in.
        """
        wanted = False
        now = self.clock()
        for rank in range(self.base_world, self.base_world + self.span()):
            if rank == self.rank:
                continue
            try:
                if not self.store.check([WANTED_KEY % rank]):
                    continue
                beat = None
                if self.store.check([BEAT_KEY % rank]):
                    beat = self.store.get(BEAT_KEY % rank)
            except Exception:
                return False
            if rank not in self._heard or beat != self._beats.get(rank):
                # The first sight counts as hearing from it, so a candidate
                # that never beats - one older than GPU-263 - still gets the
                # grace.
                self._beats[rank] = beat
                self._heard[rank] = now
            admit = self.accepted.get(rank)
            open_ = (
                now - self._heard[rank] <= JOIN_GRACE
                or (admit is not None and round_number <= admit)
            )
            if open_ and rank not in self._serving:
                self._serving.add(rank)
                logger.info(
                    "Rank %d wants into the run; writing the outer parameters "
                    "down at every boundary while it keeps asking (round %d).",
                    rank, round_number,
                )
            elif not open_ and rank in self._serving:
                self._serving.discard(rank)
                logger.warning(
                    "Rank %d asked to join and has not been heard from for "
                    "%.0f s. No more outer-state snapshots for it from round "
                    "%d; they start again if it does.",
                    rank, now - self._heard[rank], round_number,
                )
            wanted = wanted or open_
        return wanted

    def peers_at(self, round_number: int) -> List[int]:
        """Every rank this node exchanges with for round ``round_number``.

        Call it at the round boundary, before the round is trained, and use
        what it returns for that round only. Calling it once and keeping the
        list is what this module exists to stop: it is the shape
        ``_build_outer_loop`` had, and a joiner appears in it nowhere.
        """
        self.refresh(round_number)
        joined = [
            peer
            for peer, admit in sorted(self.accepted.items())
            if admit <= round_number
        ]
        base = [peer for peer in range(self.base_world) if peer != self.rank]
        # Not a correctness matter since GPU-140 - a departed number that is
        # still asked just does not answer - but asking it every round costs a
        # dial and a warning line for the rest of the run.
        for peer in base:
            if peer not in self.departed and has_left(self.store, peer):
                self.departed.add(peer)
        return [
            peer for peer in base + joined
            if peer != self.rank and peer not in self.departed
        ]

    def refresh(self, round_number: int) -> None:
        """Take in any join keys written since the last look.

        Separate from :meth:`peers_at` because a joiner calls this too — it has
        to know about *other* joiners to compute its own admission round, and
        it has no peer set of its own to ask for yet.

        **A member acknowledges a joiner here, the moment it accepts it**
        (GPU-279), and not later in :func:`serve_joins`. A boundary reads the
        announcements twice - ``serve_joins`` and then ``peers_at`` - and one
        written between the two was accepted by the second read and
        acknowledged only at the next boundary. By then this member had
        trained the round and published its report, which is all another
        member needs to reach the announced round and write it on the store;
        the joiner read that, found this acknowledgement missing, published
        nothing and asked again, every time the interleaving came round. An
        acknowledgement made where the acceptance is made is on the store
        before anything this member publishes afterwards.
        """
        for peer, admit in announced(self.store, self.base_world, self.span()).items():
            if peer == self.rank:
                continue
            known = self.accepted.get(peer)
            if known == admit:
                continue
            # At the admit round's own boundary is in time: this is read before
            # the round's peers are (GPU-213). After it is not.
            if known is None and admit < round_number:
                # Harmless while the joiner is not in: with this member's
                # acknowledgement missing it publishes nothing and asks again.
                # Not acknowledged, or it would enter a round already closed.
                try:
                    got_in = bool(self.store.check([SERVED_KEY % peer]))
                except Exception:
                    # Not known yet: looked at again at the next boundary.
                    continue
                if not got_in:
                    if self.refused.get(peer) != admit:
                        self.refused[peer] = admit
                        logger.warning(
                            "Rank %d asked to join at round %d, and this node only "
                            "sees it now, at round %d. Not taking it in: it has "
                            "contributed nothing yet, and it asks again for a later "
                            "round. Usually its link to the rendezvous is slow for "
                            "rounds this short.", peer, admit, round_number,
                        )
                    continue
                raise MembershipError(
                    "rank %d announced that it joins at round %d and this node "
                    "is only seeing that now, at round %d. It has therefore "
                    "been averaging a different set of nodes than the peers "
                    "that saw it in time, which is two models and not a "
                    "degraded one - and there is nothing to repair from here. "
                    "A store read at a round boundary outlasting a whole "
                    "round is the condition that produces this."
                    % (peer, admit, round_number)
                )
            if known is not None and admit <= round_number:
                # A re-announcement whose round has already passed. The joiner
                # writes a later number when it retries, so this is a stale
                # read rather than a new decision, and the value already held
                # is the one every member agreed on.
                continue
            if known is not None:
                logger.info(
                    "Rank %d moved its join from round %d to round %d.",
                    peer, known, admit,
                )
            else:
                logger.info(
                    "Rank %d joins the run at round %d (now at round %d).",
                    peer, admit, round_number,
                )
            self.accepted[peer] = admit
        self._acknowledge_accepted()

    def _acknowledge_accepted(self) -> None:
        """Write the acknowledgement of every accepted joiner not yet
        acknowledged. A node that joined writes them too (GPU-408): a joiner
        waits for every member still in the run, whichever way it came in.
        One that could not be written is tried again at the next read, before
        anything else this node publishes - the joiner is waiting on it, not
        the round."""
        for joiner, admit in self.accepted.items():
            if joiner in self.acknowledged_joiners:
                continue
            try:
                acknowledge(self.store, self.rank, joiner, admit)
            except Exception as exc:
                logger.warning(
                    "Could not acknowledge rank %d's join at round %d (%s); "
                    "trying again at the next boundary.", joiner, admit, exc,
                )
                continue
            self.acknowledged_joiners.add(joiner)


def want_in(store, rank: int) -> None:
    """A candidate says it exists, before it can know what to ask for.

    Two keys and not one because the two facts arrive at different times: this
    one starts the members writing their outer parameters down, and only once
    they have — and said which round they wrote — can the candidate pick the
    round it joins at and :func:`announce` it.
    """
    store.set(WANTED_KEY % rank, b"1")


def beat(store, rank: int, count: int) -> None:
    """A candidate says it is still joining: ``count`` only has to differ
    from the last one written (GPU-263). Members compare, they never subtract."""
    store.set(BEAT_KEY % rank, str(int(count)).encode("utf-8"))


def gave_up(store, rank: int) -> None:
    """Stop the members writing state down for a candidate that is in, or out.

    Best effort, and the members do not depend on it: they stop on their own
    once its heartbeat has been still for :data:`JOIN_GRACE` seconds. This only
    makes the common case stop at the next boundary instead.
    """
    try:
        store.delete_key(WANTED_KEY % rank)
    except Exception:
        pass


def leave(store, rank: int, round_number: int) -> None:
    """Declare that ``rank`` has left the run, at ``round_number``. For good."""
    store.set(LEFT_KEY % rank, json.dumps(int(round_number)).encode("utf-8"))


class RunOver(BaseException):
    """The run ended while this node was out of it (GPU-186).

    Raised from inside the training loop when a node that left to rejoin
    finds every member has left the run - finished. Nothing went wrong: there
    is no run left to train in, and ``ravex.train_loop`` ends the training
    there and records it as finished. A ``BaseException``, like
    ``KeyboardInterrupt``, so a script's own ``except Exception`` around its
    step does not swallow it and train on alone.
    """


def everyone_left(store, members) -> bool:
    """Whether every one of ``members`` has said it left the run for good."""
    return bool(members) and all(has_left(store, member) for member in members)


def has_left(store, rank: int) -> bool:
    try:
        return bool(store.check([LEFT_KEY % rank]))
    except Exception:
        return False


def acknowledge(store, member: int, joiner: int, admit_round: int) -> None:
    """One member records that it has accepted one joiner, at which round."""
    store.set(
        ACK_KEY % (member, joiner), json.dumps(int(admit_round)).encode("utf-8")
    )


def acknowledged(store, joiner: int, members: List[int]) -> List[int]:
    """Which of ``members`` have *not* acknowledged ``joiner`` yet.

    Empty means every one of them has, which is the only condition under which
    a joiner may publish its first report. A member that is gone never
    acknowledges, so the caller passes only the members still in the run -
    :func:`still_serving` - and not every node that ever was one (GPU-406).

    A member that declared its own departure (:func:`leave`, GPU-142) is not
    waited for either, even when it is passed: it said so itself.
    """
    missing = []
    for member in members:
        if has_left(store, member):
            continue
        try:
            if not store.check([ACK_KEY % (member, joiner)]):
                missing.append(member)
        except Exception:
            missing.append(member)
    return missing


def served(store, member: int, round_number: int) -> None:
    """A member records that it wrote the outer parameters down for
    ``round_number`` (GPU-406). See :data:`SERVED_KEY`."""
    store.set(SERVED_KEY % member, json.dumps(int(round_number)).encode("utf-8"))


def mark(store, membership: "Membership", round_number: int) -> None:
    """Write this member's mark for ``round_number``, once per boundary, in a
    try of its own: the round written after it has to be written even if
    this could not be (GPU-406)."""
    if membership.marked == round_number:
        return
    try:
        served(store, membership.rank, round_number)
        membership.marked = round_number
    except Exception as exc:
        logger.debug(
            "Could not mark round %d as served (%s); writing it again at the "
            "next boundary.", round_number, exc,
        )


def run_members(store, base_world: int, rank: int,
                window: int = JOIN_WINDOW) -> List[int]:
    """Every node that is or was in the run, but ``rank``: the starting
    nodes, then each announced number that got in (GPU-408).

    A number that got in wrote its mark (:data:`SERVED_KEY`) on the way in,
    and one that only announced did not: a candidate that gave up, or died
    joining, is not a member and never will be. Leaving it out matters twice
    to a joiner - it would never acknowledge, and it never says it left, so
    a run every member of which has finished would never read as over
    (:func:`everyone_left`).

    A mark that cannot be read counts as a member: deciding that a node is
    not one is the joiner deciding, on a failed call, not to wait for it.
    """
    members = [peer for peer in range(base_world) if peer != rank]
    for peer in sorted(announced(store, base_world, window)):
        if peer == rank:
            continue
        try:
            if not store.check([SERVED_KEY % peer]):
                continue
        except Exception:
            pass
        members.append(peer)
    return members


def still_serving(store, members: List[int], since: int) -> List[int]:
    """Which of ``members`` are still in the run, for a joiner that announced
    its round when the run was at round ``since``: those whose mark
    (:data:`SERVED_KEY`) is ``since`` or later (GPU-406). Freshest mark first,
    so a member that died right after marking is asked for the state last.

    A live member writes its mark at every boundary while a candidate wants
    in, and the joiner reads this only once the state of its admit round is
    on the store, two boundaries after ``since``: a member that wrote nothing
    since then has stopped passing boundaries. It is dead, and waiting for its
    acknowledgement is waiting for ever, which is what this replaces.

    ``members`` is :func:`run_members`: the starting nodes and the ones that
    joined since, which serve a joiner the same way (GPU-408).

    A member with no mark at all is left out like one with an old mark: a
    live one marks before it writes the round the joiner reads, so none is
    missing by then. A mark that cannot be read counts as live; so, in
    effect, does one its member could not write, since that member writes
    again at the next boundary and two of them pass before a mark is old
    enough to leave it out.
    """
    marks: List[Tuple[int, int]] = []
    unread: List[int] = []
    for member in members:
        try:
            if not store.check([SERVED_KEY % member]):
                continue
            last = int(json.loads(store.get(SERVED_KEY % member).decode("utf-8")))
        except Exception:
            unread.append(member)
            continue
        if last >= int(since):
            marks.append((last, member))
    marks.sort(key=lambda found: (-found[0], found[1]))
    return [member for _, member in marks] + unread


def serve_joins(store, exchange, loop, membership: "Membership") -> None:
    """The members' half, called at every round boundary. Cheap when idle.

    Two jobs, in this order:

    1. **Take in any announcement** and acknowledge it, so the joiner knows it
       is safe to publish - in :meth:`Membership.refresh`, which is where the
       acceptance is made, and before step 2 says what round this is: a joiner
       that reads its round has come checks the acknowledgements next
       (GPU-279).
    2. **Write the outer parameters down** if a candidate is waiting for them,
       under the number of the round about to start. A joiner admitted at round
       A takes the state published for A, so it starts that round holding
       exactly what everybody else holds — which is the invariant the whole
       outer loop rests on, and taking state from any earlier round would break
       it by however many rounds it was behind.

    Step 2 also writes this member's :data:`SERVED_KEY`, before the round, so
    that a joiner can tell the members still in the run from a dead one
    (GPU-406). So does every boundary at which this member has accepted a
    joiner whose round has not come, whatever the window says: a store call
    that failed reads as nobody waiting, and the mark is what the joiner
    judges this member alive by.

    Costs one store scan per boundary on a run nobody is joining, and nothing
    else: no snapshot is written until somebody asks.
    """
    round_number = int(loop.round_number)
    membership.refresh(round_number)
    seconds = membership.pace(round_number)
    if any(admit >= round_number for admit in membership.accepted.values()):
        # Before the window is asked about: `wants_state` reads a failing
        # store as nobody waiting, and a joiner this member has taken in is
        # waiting whatever the store said (GPU-406).
        mark(store, membership, round_number)

    if membership.wants_state(round_number):
        exchange.publish_state(state_payload(loop), round_number)
        # This member's own mark before the round: a joiner that reads the
        # round below reads this member as live for it (GPU-406).
        mark(store, membership, round_number)
        try:
            if seconds is not None:
                # Before the round: a joiner that reads the round reads the
                # pace it came at (GPU-234).
                store.set(PACE_KEY, json.dumps(seconds).encode("utf-8"))
            store.set(STATE_AT_KEY, json.dumps(round_number).encode("utf-8"))
        except Exception:
            pass


def run_pace(store) -> Optional[float]:
    """Seconds the members' last round took, as they wrote it, or None."""
    try:
        if not store.check([PACE_KEY]):
            return None
        seconds = float(json.loads(store.get(PACE_KEY).decode("utf-8")))
        return seconds if seconds > 0 else None
    except Exception:
        return None


def state_round(store) -> Optional[int]:
    """The round the members last wrote their outer parameters down for."""
    try:
        if not store.check([STATE_AT_KEY]):
            return None
        return int(json.loads(store.get(STATE_AT_KEY).decode("utf-8")))
    except Exception:
        return None


def join(store, exchange, loop, rank: int, base_world: int, deadline: float,
         poll: float = 0.05, window: int = JOIN_WINDOW) -> bool:
    """Take a node into a run that is already going. The joiner's whole half.

    Returns True once this node holds the run's outer parameters and is
    entitled to contribute from ``loop.round_number``; False if it ran out of
    ``deadline`` trying, having published nothing and told nobody it would.

    The order is the argument:

    1. **Say it exists**, which is what makes the members start writing their
       outer parameters down. Nothing is written for joiners on a run with
       none, so a run that never grows pays nothing for this.
    2. **Read what round they are on** and announce ``that + 1`` when it was
       read as it moved, ``that + JOIN_MARGIN`` otherwise (GPU-213), and
       later still when the store is far enough away for rounds to go by
       between the reading and the writing (GPU-643). The
       margin is a whole round of slack for every member to notice the
       announcement by the admit round's boundary, and it is what makes
       membership at a given round the same on all of them.
    3. **Wait for that round to arrive**, and take the outer parameters the
       members published *for it* — not for the round observed in step 2. A
       joiner adopting an older snapshot would start ``admit - observed``
       rounds behind everybody and stay exactly that far behind for the length
       of the run, which is ``adopt_outer_state``'s failure with a different
       cause.
    4. **Check every member still in the run acknowledged** before
       publishing anything. This is the step that turns the remaining race
       into a wasted deadline: if one member never saw the announcement, this
       node stays silent, every member closes the round without it, and they
       all close the *same* round.

    A member that died without a word is not waited for (GPU-406): it
    stopped writing :data:`SERVED_KEY`, and :func:`still_serving` leaves it
    out. Waiting for it, as this did until then, meant a run that had lost a
    starting node could never take another one - the most common case on
    rented machines, where a preempted box is replaced by a new one.

    The members are the starting nodes and every node that joined since
    (:func:`run_members`, GPU-408), asked again each time they are needed:
    one that got in while this node was waiting is a member too. So a run
    whose starting nodes have all been replaced still takes a new node.
    Once in, this node writes its own mark for the round it entered at,
    which is what makes it one of them for the next joiner.

    Throughout, the candidate beats (:func:`beat`) at least every
    :data:`JOIN_BEAT` seconds, which is what keeps the members writing the
    outer parameters down for as long as it is still trying (GPU-263).

    ``deadline`` is how long the candidate waits for a run that does not
    move. A run that does is given the rounds it takes: a join waits for the
    state to move, then for ``JOIN_MARGIN`` more rounds, and the state of the
    round it enters is written only once that round's training is over, so it
    lasts about three rounds whatever the deadline. With rounds longer than a
    third of it - five minutes against the default fifteen - no node ever got
    back in (GPU-234). So, once the run's pace is known - written by the
    members beside their round, then measured here from its moves - the
    deadline is moved to cover the rounds still to come, plus one:
    never earlier than the one given, never later than it plus the
    ``JOIN_MARGIN + 2`` rounds one join takes, and a run that stops moving
    runs it out from its last move.
    """
    # What the members wrote for the last node that joined, if one did. They
    # write it only while somebody wants in, so between joins it stays where
    # the last join left it, rounds behind the run: announcing from it names a
    # round the members have already closed, every one of them raises seeing
    # it late, and the run is over. Found when a second node joined the same
    # run (GPU-229). So it is not an observation until it has moved.
    looked = time.monotonic()
    stale = state_round(store)
    beats = 0
    beat(store, rank, beats)
    last_beat = time.monotonic()
    want_in(store, rank)
    announced_at: Optional[int] = None
    # The round the run was at when `announced_at` was chosen: a member whose
    # mark is older has stopped passing boundaries (GPU-406).
    announced_from = 0
    looked_for_members = 0.0
    # The run's pace, as this candidate sees it: when its round last moved,
    # to which round, and how long a round took (GPU-234).
    moved_at: Optional[float] = None
    moved_to: Optional[int] = None
    round_seconds: Optional[float] = None
    # The earliest that round can have started: when this node began the last
    # look that did not show it yet. A look is a few store round trips, so on
    # a far store "it just moved" can be most of a round ago (GPU-643).
    started = looked
    given = deadline

    while time.monotonic() < deadline:
        now = time.monotonic()
        if now - last_beat >= JOIN_BEAT:
            if now - last_beat > JOIN_GRACE / 2:
                # This node stood still long enough that the members may have
                # stopped writing state for it, and then the round on the
                # store is where they stopped, not where they are: the same
                # hazard as a previous join's number above, and the same
                # answer. The beat below reopens the window; the round counts
                # again once it has moved.
                stale = state_round(store)
                logger.warning(
                    "No heartbeat for %.0f s while joining; waiting for the "
                    "run's round to move before trusting it.", now - last_beat,
                )
            beats += 1
            beat(store, rank, beats)
            last_beat = now

        # A run every member has left - finished, every one of them - has
        # nobody to take this node in, and waiting would last the whole
        # deadline: on rented machines, fifteen minutes billed for a node
        # alone (GPU-186). Asked once a second, not at every poll.
        if time.monotonic() - looked_for_members >= 1.0:
            looked_for_members = time.monotonic()
            if everyone_left(store, run_members(store, base_world, rank, window)):
                logger.warning(
                    "Every member of the run has left it; there is nobody to "
                    "join. Giving up rather than waiting out the deadline."
                )
                break

        before, looked = looked, time.monotonic()
        observed = state_round(store)
        if observed is None or observed == stale:
            time.sleep(poll)
            continue

        # Seen in the poll it moved in: the members wrote it down at this
        # round's boundary a moment ago (GPU-213).
        fresh = observed != moved_to
        if observed != moved_to:
            now = time.monotonic()
            if moved_to is not None and moved_at is not None and observed > moved_to:
                round_seconds = (now - moved_at) / (observed - moved_to)
            else:
                # The members' own measure, until this node has one.
                round_seconds = run_pace(store) or round_seconds
            moved_at, moved_to = now, observed
            started = before
        if round_seconds is not None and moved_at is not None and announced_at is not None:
            # The rounds until the announced one is over, from the last move,
            # and one more for the members' reports and the fetch.
            # Never past the deadline given plus as many rounds as one join
            # takes: a run that keeps moving while this node keeps failing to
            # get in (a member that never acknowledges) is not waited on
            # for ever.
            to_come = max(0, announced_at - observed) + 2
            deadline = max(given, min(moved_at + to_come * round_seconds,
                                      given + (JOIN_MARGIN + 2) * round_seconds))

        # One round when this node announces at the start of the round it saw
        # and a round is long enough to cover the store round trips; two
        # otherwise, whenever it saw it (GPU-213).
        quick = fresh and round_seconds is not None and round_seconds >= FRESH_ROUND_SECONDS
        margin = JOIN_MARGIN_FRESH if quick else JOIN_MARGIN
        if announced_at is None or announced_at < observed:
            # Either the first go, or the round announced has been passed
            # while this node was still getting ready - which is a join that
            # did not happen rather than one that half happened, because
            # nothing was published under it.
            asked = time.monotonic()
            highest = observe(store, base_world, window) or -1
            if round_seconds:
                # How old the round will be when the key lands, taking the
                # write for as long as the read just made. Half a round of
                # slack, since no two rounds last the same.
                now = time.monotonic()
                age = (now - started) + (now - asked)
                margin = max(margin, 1 + int(age / round_seconds + 0.5))
            announced_at = max(observed + margin, highest + 1)
            announced_from = observed
            announce(store, rank, announced_at)
            logger.info(
                "Asked to join at round %d (the run is at round %d).",
                announced_at, observed,
            )
            continue

        if observed < announced_at:
            time.sleep(poll)
            continue

        # Only a member still in the run can keep this node out: one that died
        # without a word never acknowledges, and waiting for it kept every
        # replacement out of a run that had lost a starting node (GPU-406).
        # Read here and not once at the start: a node that got in meanwhile
        # is one of them (GPU-408).
        #
        # The wait is for every member, the verdict only for the ones that
        # marked a round since the announcement. A live member can reach the
        # admit round's boundary after this node, with a mark from before it,
        # and is given a moment to acknowledge there (GPU-568). It is not
        # refused over such a mark: a node that died just before the
        # announcement has exactly that one, and a run slow to move after
        # losing it gave the joiner no second announcement in time.
        members = run_members(store, base_world, rank, window)
        live = still_serving(store, members, announced_from)
        missing = acknowledged(store, rank, members)
        if missing:
            # The first member to pass the boundary wrote the round; the
            # others pass it within moments and acknowledge as they do. With
            # one round of margin they meet the announcement at this very
            # boundary, so a few of them are often still on their way
            # (GPU-213): a moment is waited for them, not a round.
            patience = min(ACK_WAIT_MAX, ACK_WAIT_SHARE * (round_seconds or 0.0)) or poll
            until = min(deadline, time.monotonic() + max(patience, 2 * poll))
            while missing and time.monotonic() < until:
                time.sleep(poll)
                members = run_members(store, base_world, rank, window)
                live = still_serving(store, members, announced_from)
                missing = acknowledged(store, rank, members)
            missing = [member for member in missing if member in live]
        if missing:
            logger.warning(
                "Round %d arrived and rank(s) %s never acknowledged this "
                "node. Publishing nothing - every member closes this round "
                "without it, which is the same round for all of them - and "
                "asking again for a later one.",
                announced_at,
                ", ".join(str(member) for member in missing),
            )
            # A fresh, later announcement - once the round has moved, which is
            # what `stale` waits for. Without it this branch came straight
            # back here: 65,711 copies of the warning above in a few seconds
            # of `test_a_joiner_publishes_nothing_until_every_member_acknowledged`,
            # spinning on the GIL the members' threads needed (GPU-263).
            announced_at = stale = observed
            continue

        # The live members first, freshest mark first: a dead one is a dial
        # that fails, and on a machine that is gone rather than refusing it is
        # a dial that hangs.
        state = exchange.fetch_state(
            live + [member for member in members if member not in live],
            announced_at, _expectation(state_payload(loop)), deadline,
        )
        if state is None:
            logger.warning(
                "No member served the outer parameters for round %d. Asking "
                "again for a later round.", announced_at,
            )
            announced_at = stale = observed
            continue

        apply_state(loop, state.delta)
        loop.round_number = announced_at
        loop.steps_this_round = 0
        try:
            # In, and from here one of the members a later joiner waits for
            # and takes the state from (GPU-408). A mark that could not be
            # written is written at this node's next boundary that serves.
            served(store, rank, announced_at)
        except Exception as exc:
            logger.debug("Could not mark round %d as served (%s).", announced_at, exc)
        gave_up(store, rank)
        logger.info(
            "Joined the run at round %d, holding the outer parameters every "
            "member holds.", announced_at,
        )
        return True

    gave_up(store, rank)
    return False


def _expectation(outer):
    from ravex._dist import report as _report

    return _report.expectation(outer)


#: How the two halves of a joiner's state share one report. A parameter name
#: can contain dots and slashes — ``0.weight`` — so the separator is one that
#: cannot: ``::``.
OUTER_PREFIX = "outer::"
MOMENTUM_PREFIX = "momentum::"
MODEL_STEPS_KEY = "ravex::model_steps"
#: H as the run has decided it, and the H decided for the next round: 0 for
#: none (GPU-231).
INNER_STEPS_KEY = "ravex::inner_steps"
#: The outer optimizer's own count of steps taken, which ``momentum_warmup``
#: ramps over (GPU-618). A node that took the buffer without it would weigh the
#: same buffer at a different momentum from everyone else.
OPTIMIZER_ROUNDS_KEY = "ravex::optimizer_rounds"


def state_payload(loop) -> Dict[str, object]:
    """What a joining node has to be handed. **Not just the parameters.**

    The outer optimizer's momentum buffer goes with them, and leaving it out is
    not a small loss — it is the same defect GPU-110 found one floor up with
    Adam's moments, wearing different clothes. The buffer is what carries a
    direction several rounds agreed on through a round where one node dominated
    the average, so a node that arrives with an empty one applies a *different*
    update to the same gradient from its very first round. Every node then
    holds a different model, immediately, and nothing raises: the loss falls,
    the rounds close over everybody.

    Found exactly that way — the first version of this shipped ``loop.outer``
    alone and ``torch.equal`` failed on the joiner in the round it entered, by
    far more than a last-place difference.

    What is *not* shipped is ``lr``, ``momentum`` and ``nesterov``: those are
    configuration, and a joiner whose configuration differs from the run's has
    a problem this transfer would hide rather than fix.
    """
    import torch

    buffers = getattr(loop.optimizer, "buffers", {}) or {}
    payload: Dict[str, object] = {}
    for name, value in loop.outer.items():
        payload[OUTER_PREFIX + name] = value
        # **Both halves, always, even before a single outer step has been
        # taken.** A payload whose shape depends on how old the run is cannot
        # be described in advance, and the joiner has to describe it: the
        # report format checks what arrived against what was expected, and a
        # node that has never stepped expects half of what a running one
        # sends. Zeros are not a stand-in here either — they are exactly what
        # an absent buffer means, because the first step does
        # ``buffer.mul_(momentum).add_(grad)`` and a zero buffer gives ``grad``,
        # which is what the ``buffer is None`` branch produces.
        buffer = buffers.get(name)
        payload[MOMENTUM_PREFIX + name] = (
            buffer if buffer is not None else torch.zeros_like(value)
        )
    # The model's step count (GPU-135), so the joiner's metrics continue the
    # run's axis instead of starting one of their own at zero. An integer
    # tensor, which no `save_dtype` cast touches.
    payload[MODEL_STEPS_KEY] = torch.tensor(int(getattr(loop, "model_steps", 0)), dtype=torch.int64)
    # H as the run decided it (GPU-231): a joiner holding the configured start
    # instead would close its rounds at a different step from everyone else.
    # Shipped even when H is fixed, so the payload has one shape.
    payload[INNER_STEPS_KEY] = torch.tensor(
        [
            int(getattr(loop, "inner_steps", None) or 0),
            int(getattr(loop, "pending_inner_steps", None) or 0),
        ],
        dtype=torch.int64,
    )
    payload[OPTIMIZER_ROUNDS_KEY] = _optimizer_rounds(loop)
    return payload


def _optimizer_rounds(loop):
    import torch

    return torch.tensor(int(getattr(loop.optimizer, "rounds", 0)), dtype=torch.int64)


def apply_state(loop, payload: Dict[str, object]) -> None:
    """Put a :func:`state_payload` into this node's loop, and into its model."""
    import torch

    outer = {}
    buffers = {}
    for key, value in payload.items():
        if key.startswith(OUTER_PREFIX):
            outer[key[len(OUTER_PREFIX):]] = value
        elif key.startswith(MOMENTUM_PREFIX):
            buffers[key[len(MOMENTUM_PREFIX):]] = value
        elif key == MODEL_STEPS_KEY:
            loop.model_steps = int(torch.as_tensor(value).item())
        elif key == INNER_STEPS_KEY:
            current, pending = (int(v) for v in torch.as_tensor(value).tolist())
            if current and getattr(loop, "inner_steps", None) is not None:
                loop.inner_steps = current
                loop.pending_inner_steps = pending or None
        elif key == OPTIMIZER_ROUNDS_KEY:
            loop.optimizer.rounds = int(torch.as_tensor(value).item())

    if not outer:
        raise MembershipError(
            "the state served for this join carries no outer parameters. "
            "Adopting the momentum alone would leave this node training its "
            "own weights inside everyone else's average."
        )
    loop.outer = outer
    loop.optimizer.buffers = buffers
    loop.write_back()


#: The round a run's starting state was taken at, beside :data:`MODEL_STEPS_KEY`
#: in the seed (GPU-212): a resumed run carries on from its source's round.
ROUND_KEY = "ravex::round"


def seed_payload(loop) -> Dict[str, object]:
    """:func:`state_payload` and the round: what a run starts from."""
    import torch

    payload = state_payload(loop)
    payload[ROUND_KEY] = torch.tensor(int(getattr(loop, "round_number", 0)), dtype=torch.int64)
    return payload


#: How long the node a run's starting state comes from may go without
#: answering at all before this node gives up on it (GPU-443): no connection,
#: no "not yet", nothing. A source still writing the state answers "not yet",
#: so this is not how long the state may take; it is how long a node that is
#: gone is waited for. 900 s of asking a dead peer every 0.2 s kept a rented
#: GPU busy doing nothing, and would then have trained alone.
SOURCE_SILENCE = 120.0

#: Seconds between two asks for the run's starting state (GPU-213).
SEED_POLL = 0.05

#: Where the source of a run's starting state writes a digest of it, before
#: the state itself: the job's digest, then the source's rank (GPU-213).
SEED_DIGEST_KEY = "ravex/gpu213/seed-digest/%s/%d"

#: How long a node waits for the source's digest before downloading the state
#: anyway. The source writes it the moment it is decided, before anything
#: else; a source that has not by now is slow or gone, and the transfer's own
#: wait (:data:`SOURCE_SILENCE`) is the one that tells the two apart.
DIGEST_PATIENCE = 10.0


def state_digest(loop) -> str:
    """A SHA-256 of what :func:`seed_payload` would hold, without building it
    (GPU-213): every entry's name, dtype, shape and bytes, in name order.

    Two nodes whose digests are equal hold the same starting state bit for
    bit, so the one that is not the source has nothing to download. Bytes, not
    values: a ``-0.0`` and a ``0.0`` are different states here, as they would
    be on the wire. A momentum not allocated yet is hashed as the zeros the
    payload would ship, a slice at a time, so a node that has never stepped
    does not allocate a buffer the size of its model to be hashed (GPU-443).
    """
    import ctypes
    import hashlib

    import torch

    def entries():
        buffers = getattr(loop.optimizer, "buffers", {}) or {}
        for name, value in loop.outer.items():
            yield OUTER_PREFIX + name, value
            buffer = buffers.get(name)
            yield MOMENTUM_PREFIX + name, buffer if buffer is not None else (value.dtype, tuple(value.shape))
        yield MODEL_STEPS_KEY, torch.tensor(int(getattr(loop, "model_steps", 0)), dtype=torch.int64)
        yield INNER_STEPS_KEY, torch.tensor(
            [int(getattr(loop, "inner_steps", None) or 0), int(getattr(loop, "pending_inner_steps", None) or 0)],
            dtype=torch.int64,
        )
        yield ROUND_KEY, torch.tensor(int(getattr(loop, "round_number", 0)), dtype=torch.int64)
        yield OPTIMIZER_ROUNDS_KEY, _optimizer_rounds(loop)

    digest = hashlib.sha256()
    for name, value in sorted(entries(), key=lambda entry: entry[0]):
        digest.update(name.encode("utf-8"))
        if isinstance(value, tuple):
            dtype, shape = value
            digest.update(str(dtype).encode("utf-8"))
            digest.update(repr(shape).encode("utf-8"))
            left = torch.empty(shape, dtype=dtype, device="meta").numel() * torch.empty((), dtype=dtype).element_size()
            zeros = bytes(1 << 20)
            while left:
                digest.update(zeros[: min(left, len(zeros))])
                left -= min(left, len(zeros))
            continue
        value = torch.as_tensor(value).detach()
        digest.update(str(value.dtype).encode("utf-8"))
        digest.update(repr(tuple(value.shape)).encode("utf-8"))
        if value.numel():
            # A tensor of one element counts as contiguous whatever its stride
            # (torch's check looks at numel), so neither `.contiguous()` nor
            # `.clone()` normalises it, and an empty one keeps the stride it
            # was sliced to. Both make `.view(uint8)` raise, and one of them
            # now and then holds a parameter of one scalar (GPU-568).
            row = value.cpu().reshape(-1)
            if row.stride(-1) != 1:
                row = torch.empty(row.numel(), dtype=row.dtype).copy_(row)
            flat = row.view(torch.uint8)
            # The bytes where they lie, with no copy and no NumPy: the
            # free-threaded build has none, and `.numpy()` raised there.
            digest.update((ctypes.c_char * flat.numel()).from_address(flat.data_ptr()))
    return digest.hexdigest()


class PeerSilent(RuntimeError):
    """A peer this node cannot do without stopped answering (GPU-443).

    Not a loop that could not be had, after which a node may train alone: the
    run is several nodes, and the job ends so its machine is given back.
    """


def seed_expectation(loop) -> Dict[str, Tuple[str, Tuple[int, ...]]]:
    """What :func:`seed_payload` would hold, by name, dtype and shape, without making it.

    The momentum is described as the outer parameter it goes with, which is
    what ``torch.zeros_like`` would have made of it.
    """
    def described(value) -> Tuple[str, Tuple[int, ...]]:
        return str(value.dtype).replace("torch.", ""), tuple(value.shape)

    expected: Dict[str, Tuple[str, Tuple[int, ...]]] = {}
    buffers = getattr(loop.optimizer, "buffers", {}) or {}
    for name, value in loop.outer.items():
        expected[OUTER_PREFIX + name] = described(value)
        buffer = buffers.get(name)
        expected[MOMENTUM_PREFIX + name] = described(buffer if buffer is not None else value)
    expected[MODEL_STEPS_KEY] = ("int64", ())
    expected[INNER_STEPS_KEY] = ("int64", (2,))
    expected[ROUND_KEY] = ("int64", ())
    expected[OPTIMIZER_ROUNDS_KEY] = ("int64", ())
    return expected


def adopt_run_state(loop, exchange, source: int, rank: int, deadline: float) -> bool:
    """Make every node start from ``source``'s state: its outer parameters,
    its momentum, its round and its model's steps (GPU-212).

    What :func:`ravex._dist.exchange.adopt_outer_state` does for the
    parameters alone, which was enough while every run started from scratch -
    no momentum, round 0 - and is not once a run can resume: a node resumed
    with momentum and a node without would apply different updates to the
    same gradient from the first round. Written exactly, never cast, as for a
    joiner (:meth:`DeltaExchange.publish_state`), so the source holds what the
    others read without adopting its own.

    Every node, the source too, then puts the outer parameters into its model:
    what one node trained after the last round closed the others never saw,
    and the run goes on from the round's start on all of them. Returns
    whether this node holds the shared state.
    """
    from ravex._dist.exchange import SEED_ROUND, _job_digest

    store = getattr(exchange, "store", None)
    scope = getattr(exchange, "scope_base", None) or getattr(exchange, "scope", None)
    digest_key = SEED_DIGEST_KEY % (_job_digest(scope), int(source))
    if rank == source:
        payload = seed_payload(loop)
        # The digest first: it is all a node holding the same state needs,
        # and it is on the store long before the state is served.
        try:
            if store is not None:
                store.set(digest_key, state_digest(loop).encode("utf-8"))
        except Exception as exc:
            logger.debug("Could not write the starting state's digest (%s); the others download it.", exc)
        exchange.publish_state(payload, SEED_ROUND)
        apply_state(loop, payload)
        loop.steps_this_round = 0
        return True
    # **The same state needs no transfer (GPU-213).** A run that starts fresh
    # has every node build its model from the same seed, so each usually holds
    # the source's state already, and downloading it cost the first round a
    # whole transfer: 40 s of 0.5 GB on the benchmark's link, a node training
    # while the other waited. torchft skips its own with ``init_sync=False``
    # by assuming the seeds agree; here it is checked, bit for bit, and any
    # difference - another seed, a resume, a model built otherwise - takes the
    # transfer below as before.
    theirs = None
    if store is not None:
        until = min(deadline, time.monotonic() + DIGEST_PATIENCE)
        while time.monotonic() < until:
            try:
                if store.check([digest_key]):
                    theirs = store.get(digest_key).decode("utf-8")
                    break
            except Exception:
                break
            time.sleep(SEED_POLL)
    if theirs is not None and theirs == state_digest(loop):
        # What the source does with its own: the outer parameters into the
        # model, and the round from its start.
        loop.write_back()
        loop.steps_this_round = 0
        logger.info(
            "This node already holds node %d's starting state (the same digest): "
            "nothing to download.", source,
        )
        return True
    # Asked again until it is there: a state is served without waiting - a
    # joiner reads off the store which round to ask for - and the source may
    # still be writing it when the others ask, all of them having decided at
    # the same moment who it is.
    # Described, not built: the payload of a loop that has never stepped holds
    # a zero momentum the size of the model, made only to be measured
    # (GPU-443).
    expected = seed_expectation(loop)
    state = None
    started = time.monotonic()
    while state is None and time.monotonic() < deadline:
        state = exchange.fetch_state([source], SEED_ROUND, expected, deadline)
        if state is None:
            heard = exchange.answered_at(source)
            silent = time.monotonic() - (heard if heard is not None else started)
            if silent > SOURCE_SILENCE:
                raise PeerSilent(
                    "node %d, which the run's starting state comes from, has not "
                    "answered for %.0fs: it is gone. Ending this job rather than "
                    "waiting for it or training alone" % (source, silent)
                )
            # The source writes the state the moment every node has decided
            # it is the source, so it is usually there within a few tens of
            # milliseconds; at 0.2 s a node waited about that long on every
            # start, twice when the first ask came early (GPU-213). An ask
            # answered "not yet" is a dial and a few bytes.
            time.sleep(SEED_POLL)
    if state is None:
        return False
    apply_state(loop, state.delta)
    value = state.delta.get(ROUND_KEY)
    loop.round_number = int(value.item() if hasattr(value, "item") else value)
    loop.steps_this_round = 0
    return True
