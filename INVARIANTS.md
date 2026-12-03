# Invariants

What Ravex assumes without saying, written down: each with the evidence that
it holds — an argument, an exhaustion of a small domain, or a property over
random histories — or the counterexample that showed it did not. Found while
turning every fixed bug into a property (GPU-568), the way Moonclip did it
(GPU-564); keep it current when a change touches one of them.

Three kinds of evidence, strongest first:

- **Argument**: the code cannot do otherwise, in a sentence or two. As good as
  a proof only where the argument is exhaustive — a pure function over a
  finite domain, a flag no other path writes.
- **Exhaustion**: every input, enumerated. Used where the domain is small
  enough to walk.
- **Property**: a seeded loop over thousands of random inputs or histories,
  in `tests/unit/test_properties_*.py`. Evidence, not proof;
  `RAVEX_PROPERTY_CASES=2000` lengthens the hunt.

Ravex has no formal verifier: the interesting state is a training loop's, and
what can be checked about it is how a choice behaves over histories, which is
what the properties generate.

## The step and the boundary

| Invariant | Evidence | History |
|---|---|---|
| The step counter advances once per optimizer step, not per micro-batch: gradient accumulation needs no special handling. | Argument: `on_step` runs from the patched `optimizer.step()`, and `step()` fires once per accumulation cycle by construction. Only the first registered optimizer counts, so a GAN's two do not double it. | GPU-276 |
| No checkpoint is written in the middle of an iteration. | Argument: `on_step` only raises `_checkpoint_due`; collection happens at `on_batch_boundary`, which every boundary has to pass. The exception is the documented hatch for a loop with no boundary at all, and it costs a learning rate one step stale. | GPU-142, GPU-276 |
| `on_batch_boundary` runs once per iteration however many forwards a step does. | Property: `test_one_boundary_per_step_however_many_micro_batches` (four forwards, one boundary); `_iteration_armed` is cleared there and set again by the step. | GPU-276 |
| A resume happens before the first step trains, not in the hook after it. | Argument: `on_batch_boundary` calls `resume_if_ready` at the top of the first iteration, and `on_step` calls it too — later, and only for a loop with no boundary (GPU-275). Checked by `test_the_step_says_where_the_run_resumed_before_the_first_step`. | GPU-275 |

## Checkpoints and resume

| Invariant | Evidence | History |
|---|---|---|
| A run split in two ends on exactly the weights of the same run done in one go. | Property: `test_a_run_stopped_after_drawing_its_next_batch_resumes_on_the_same_batches`, `test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run` (every batch position), and `test_a_split_run_ends_where_the_unbroken_one_does` on both boundary paths. | GPU-275, GPU-367, GPU-519 |
| The checkpoint of step N holds the RNG as step N left it, not as the next batch's draw did. | Argument: `keep_rng_at_step` captures at the end of the step, and `rng_for_checkpoint` uses it only while `step_count` still names that step; the boundary that materialises the checkpoint comes after the draw. Property: the same resume properties. | GPU-367 |
| A checkpoint carries every random source there is — torch CPU and CUDA, Python's, NumPy's — as the step left them. | Argument: `keep_rng_at_step` collects all of them at the end of every step, and `rng_for_checkpoint` hands that capture to every checkpoint of the step. Leaving NumPy's out of the per-step capture saves 33 µs a step (`bench/hook_overhead.py`) but saves a loop that draws its batch with `np.random` one draw late, the GPU-367 bug again: not taken (GPU-568). | GPU-548, GPU-367 |
| A resume lands on the newest step that reads, never on a broken one, and never swaps a named step for another. | Property: `test_the_newest_readable_step_is_always_the_one_resumed`, `test_a_named_step_is_resumed_or_refused_never_swapped`, `test_a_resume_chooses_the_newest_step_that_reads`. | 0.0.6, GPU-206 |
| Ranks with a store each resume together, on a step every one of them reads. | Property: `test_ranks_with_their_own_stores_resume_together_at_a_step_every_one_reads`, `test_a_shared_checkpoint_resumes_where_every_rank_has_its_own_random_state`. | GPU-241, GPU-111 |
| The bucket never offers a step the run did not save, and refills an empty store without touching a full one. | Property: `test_the_checkpoints_offered_are_the_ones_the_bucket_holds`, `test_an_empty_store_is_refilled_from_the_bucket_and_a_full_one_never`. | GPU-422 |
| What a checkpoint holds of every rank is kept after retention removed the step itself. | Property: `test_every_audited_step_keeps_a_fingerprint_whatever_retention_removes`. | GPU-136, GPU-133, GPU-539 |

## The data split and the sampler

| Invariant | Evidence | History |
|---|---|---|
| The starting nodes' parts are disjoint and together are the epoch, strided as torch would build them. | Property: `test_starting_nodes_read_disjoint_strided_parts_that_cover_the_epoch`. | GPU-256, GPU-417 |
| A sampler widened back across nodes is the run-wide one torch would have built. | Property: `test_a_distributed_sampler_widened_across_nodes_is_the_run_wide_one_torch_would_build`. | GPU-417 |
| A resume after any batch reads exactly the rest of the uninterrupted run — same indices, same order, per node. | Property: `test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run`, over every batch position. | GPU-417, GPU-519 |
| A resume that lands exactly on an epoch boundary does not replay that epoch. | Argument: the epoch offset is installed on every restore, guarded by `already_shifted`; found as a counterexample by the property above. | Found and fixed under GPU-568 |

## Joining a run in progress

| Invariant | Evidence | History |
|---|---|---|
| Membership is a pure function of the round number: every member computes the same set for round R, whenever it reads. | Argument: a joiner writes `admit_round` once and never rewrites it; a member reads the keys and admits `admit_round <= R`. Property: `test_every_join_history_keeps_the_membership_invariants`. | GPU-140, GPU-213 |
| A joiner is admitted only with the acknowledgement of every member that is still serving. | Still serving means it marked a round since the one the joiner announced from. Argument: `join` waits a moment for every member's acknowledgement and is refused only by those; a mark older than the announcement is also what a node that just died has, so it never refuses. Property: the same; `test_a_member_that_died_before_the_announcement_does_not_cost_a_refused_round`. | GPU-406, GPU-568 |
| A joiner that dies costs its key and nothing else. | Argument: the key is monotone and never withdrawn; an absent report is the departure case, which the round already tolerates. Property: the same, with members dying mid-history. | GPU-121 |
| A member that reads a join key after the round it affects has no repair and says so. | Argument: it raises `MembershipError` instead of diverging silently — a store read slower than a whole round on a node already unwell. | GPU-121 |
| Rounds longer than the joiner's deadline cost the same as short ones. | Property: the fake clock runs a 10 ms round and a round longer than the deadline through the same history. | GPU-234 |

## The outer round

| Invariant | Evidence | History |
|---|---|---|
| Every node that applies a round applies the same set. | Property: `test_every_node_that_applies_a_round_applies_the_decided_set`, over a fake network with random reachability and deaths. | GPU-140, GPU-142 |
| A node averages its own delta exactly as its peers read it, cast included. | Property: `test_a_node_averages_its_own_delta_as_its_peers_read_it`. | GPU-118 |
| The order of tensors, reports and proposals changes nothing. | Property: `test_combine_does_not_depend_on_the_order_of_anything` (a 96-tensor model in random order, GPU-122). | GPU-122 |
| One proposer survives a race, and a lone proposer that dies leaves no split. | Property: `test_racing_proposers_on_a_lossy_store_all_get_one_of_the_proposals`, `test_a_lone_proposer_that_dies_leaves_no_survivor_split`, `test_racing_proposals_of_h_leave_every_node_on_one_h`. | GPU-140 |
| A decision that cannot be read, or has the wrong types, is never applied. | Property: `test_an_unreadable_decision_is_never_applied`, `test_a_decision_of_the_wrong_types_is_not_applied`. | GPU-142 |
| The run starts from the furthest node, whoever asks first, and a rendezvous that is gone is asked once. | Property: `test_the_run_starts_from_the_furthest_node_whoever_asks_first`, `test_a_rendezvous_that_is_gone_is_asked_once_and_never_guessed_past`. | GPU-213 |
| Codecs decode everything they encode, and a round trip is nearest-sign-preserving and idempotent. | Property: `test_every_code_decodes_to_a_value_that_encodes_back_to_it`, `test_a_round_trip_is_nearest_sign_preserving_and_idempotent`, `test_error_feedback_carries_exactly_what_the_wire_dropped`. | GPU-122 |
| A round's wait is never counted as training. | Property: `test_a_round_s_wait_never_counts_as_training`. | GPU-522 |
| An automatic `h` gives the run its rounds and aims at its share. | Property: `test_an_automatic_h_leaves_the_run_its_rounds_and_aims_at_its_share`. | GPU-230 |

## Metrics and money

| Invariant | Evidence | History |
|---|---|---|
| `prepare` turns a logged value into a scalar or raises; it never blocks on device work, and a bad value is reported on its first call. | Argument: the device path queues and reads nothing back; `Raises TypeError` for what it cannot chart. Property: `test_anything_a_checkpoint_holds_decodes_without_raising_and_shard_dim_only_refuses` covers the adjacent decode path. | GPU-436 |
| The goodput sums are additive: what a window adds is exactly what the step spent, and a lost tail is counted once. | Property: `test_a_round_s_wait_never_counts_as_training`; the throttle writes `goodput.json` at most once a second (GPU-522, GPU-568). | GPU-522 |
| The cadence warning is said once, and only when the measured cost holds. | Property: `test_the_cadence_warning_is_said_once_and_only_when_the_cost_holds`. | GPU-367 |
| Between two checkpoints, how many saves happen is Moonclip's call, and rank 0 makes it for every rank. | Argument: `_follow_rank_zero` applies rank 0's `every` on every rank; `_share_cadence` sends it at the checkpoint they all enter. | GPU-517, GPU-520 |

## Bytes on the wire and on disk

| Invariant | Evidence | History |
|---|---|---|
| Two nodes with equal `state_digest` hold the same starting state bit for bit, and unequal digests mean unequal bits. | Property: `test_state_digest_is_equal_exactly_when_the_bits_are` — bytes, not values, so `-0.0` differs from `0.0`; unallocated momentum hashes as the zeros it would ship. | GPU-213, GPU-443 |
| A wire tensor is the bytes themselves, with no copy, and a zero-length one is a zero-length block. | Property: `test_wire_tensors_are_the_bytes_themselves_without_a_copy`; the empty case was found as a counterexample and fixed (`torch.frombuffer` refuses a zero-length buffer). | Found and fixed under GPU-568 |
| Object collectives hand every rank every value bit for bit, without NumPy. | Property: `test_all_gather_object_without_numpy_hands_every_rank_every_value_bit_for_bit`, `test_broadcast_object_without_numpy_hands_the_source_value_to_every_rank`. | GPU-267 |
| Placements decode to what was encoded, and `shard_dim` answers or refuses by name — never guesses. | Property: `test_placements_decode_to_what_was_encoded_and_shard_dim_answers_or_refuses_by_name`, `test_a_shard_whose_dim_encode_never_writes_decodes_to_unknown`. | GPU-443 |
| A reshard reads every row exactly once, from a rank that holds it. | Property: `test_a_reshard_reads_every_row_exactly_once_from_a_rank_that_holds_it`. | GPU-443 |

## Where it does not hold

The counterexamples found while writing the properties down. Each is either
fixed above or deliberate and documented where it lives.

- **The learning rate in a checkpoint taken by the no-boundary hatch.** It is
  the value before `scheduler.step()` of that iteration: one step stale, by
  design and said so at `_runtime.py`. Every loop that calls
  `ravex.batch_boundary()` or iterates a dataloader is exact.
- **A member that reads a join key after the round it affects.** Membership
  raises rather than repairing: the models have already parted.
- **`_save_due` with a window.** Whether a step saves is Moonclip's answer at
  that step, not a function of the step number; a rank that did not hear rank 0
  follows `_rank_zero_every` until the next checkpoint (GPU-520).
- **`state_digest` and a model whose parameters are not float tensors.** The
  digest is over the bytes of what the payload would ship, so a non-float
  parameter is hashed by its storage bytes and a resume restores them as such;
  `test_float_buffers_are_exactly_the_floating_ones_a_checkpoint_carries`
  is the property that keeps the two views in step.
