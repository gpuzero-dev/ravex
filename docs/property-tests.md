# Property tests: the catalogue (GPU-568)

What the four property files generalise, and what they still do not.

## What was counted

`CHANGELOG.md` has 46 `### Fixed` sections between 0.0.2 (2026-08-17) and
0.22.1 (2026-12-01), holding 101 bullets. Seven are not runtime defects and
are left out: four documentation corrections (the 0.12.0 pip note, the 0.11.1
Neptune CSV note, the 0.11.0 dashboard demo, the 0.11.0 README anchor), one
missing CLI flag (`ravex --version`, 0.11.0), and two release/packaging
bullets (0.0.3's sdist changelog and 0.0.2's version in two places; the latter
is checked by `test_version_is_single`, but it is a release check, not a
runtime property). **94 bullets are catalogued.**

The property files also generalise bugs recorded under `### Added` and
`### Changed` (GPU-417, GPU-212, GPU-241, GPU-282, GPU-283, GPU-148,
GPU-209) and one issue absent from the changelog (GPU-133). Those are outside
this count; the rows below are the `### Fixed` bullets only.

## Method

- **pinned** - an example test in `tests/unit` or `tests/distributed` pins
  the same behaviour. The cell names the test; most quote the id in the test
  or its file, and a few pin the mechanism without quoting it. A bullet with
  no id is pinned by the test named for the bug. The cell gives one
  `file::test`, or several when the fix has several parts.
- **property** - one of the four `tests/unit/test_properties_*.py`
  generalises it. The seed loop is `for seed in range(N)` over
  `random.Random(seed)`, and a failure prints the seed. `RAVEX_PROPERTY_CASES`
  raises `N`: in `data` and `outer` it replaces the default, in `membership`
  it replaces `CASES`, in `resume` it multiplies. The default is in
  parentheses.
- **gap** - neither.

`unit/` is `tests/unit/`, `dist/` is `tests/distributed/`, and
`props/data.py`, `props/membership.py`, `props/outer.py`, `props/resume.py`
are the four property files.

## The catalogue

Newest first, as the changelog has them. A bullet can be both pinned and
property; the cell says so.

| Version | Issue | The bug, in one line | Coverage | Where |
|---|---|---|---|---|
| 0.22.1 | GPU-541 | Two `ravex ship` on one store both sent the backlog | pinned | unit/test_ship.py::test_two_ships_on_one_store_do_not_both_send |
| 0.22.0 | GPU-547 | A finished FSDP run died at exit with SIGABRT | pinned | unit/test_train_loop.py::test_cycles_are_collected_before_the_interpreter_finalizes |
| 0.21.2 | GPU-548 | Every DDP rank resumed with rank 0's random state | pinned + property | dist/test_ddp_buckets_nodes.py::test_a_resume_gives_each_rank_its_own_random_state; props/resume.py::test_a_shared_checkpoint_resumes_where_every_rank_has_its_own_random_state (30 seeds) |
| 0.21.2 | GPU-443 | CPU training paid the mmap threshold on every activation | pinned | unit/test_memory.py::test_activation_holds_it_only_with_cuda |
| 0.21.1 | GPU-542 | A DDP resume on 3+ ranks drifted after the first step | pinned | dist/test_ddp_buckets_nodes.py::test_a_resume_reproduces_the_uninterrupted_run |
| 0.21.1 | GPU-543 | An FSDP resume failed with an SGD that holds no tensors | pinned | dist/test_ddp_buckets_nodes.py::test_a_resume_reproduces_the_uninterrupted_run (fsdp/sgd) |
| 0.20.2 | GPU-539 | An audit fingerprint was null for a step being written | pinned + property | unit/test_audit.py::test_the_previous_step_is_fingerprinted_before_the_next_save_starts; props/resume.py::test_every_audited_step_keeps_a_fingerprint_whatever_retention_removes (300 seeds) |
| 0.20.1 | GPU-530 | `latest_step` returned a pinned step a resume had abandoned | pinned + property | unit/test_backends.py::test_after_a_resume_to_an_older_step_the_latest_is_the_last_saved; props/resume.py::test_the_latest_step_is_the_last_saved_after_any_history_of_resumes (15 seeds) |
| 0.18.0 | GPU-521 | Auto-H counted the wait for a round as training | pinned + property | unit/test_dist_outer.py::test_a_wait_for_a_round_in_flight_is_not_training; props/outer.py::test_a_round_s_wait_never_counts_as_training (200 seeds) |
| 0.17.0 | GPU-520 | Sharded ranks saved at different steps, then hung | pinned | unit/test_rank_zero_cadence.py::test_rank_one_saves_where_rank_zero_said |
| 0.17.0 | GPU-519 | A Trainer resume mid-epoch skipped one batch | property | props/data.py::test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run (120 seeds) |
| 0.16.2 | GPU-213 | A finishing node waited for peers dead rounds ago | pinned | dist/test_dist_exchange_nodes.py::test_leaving_waits_only_for_the_peers_the_last_round_was_decided_with |
| 0.16.1 | GPU-517 | Listing checkpoints held the training loop for its own write | pinned | unit/test_ship.py::test_a_checkpoint_lists_the_store_off_the_training_thread |
| 0.15.1 | GPU-516 | The optimizer check was skipped when the store opened to resume | pinned | unit/test_backends.py::test_the_same_when_the_run_looked_for_a_checkpoint_to_resume_first |
| 0.15.0 | GPU-516 | A run whose optimizer outweighs its deltas wrote two fulls | pinned | unit/test_backends.py::test_nothing_is_saved_before_the_first_checkpoint_and_every_checkpoint_is |
| 0.14.12 | GPU-504 | The checkpoint list reached the backend only at checkpoint steps | pinned | unit/test_ship.py::test_the_list_reaches_the_backend_before_the_first_checkpoint_step |
| 0.14.11 | GPU-501 | Starting nodes waited silently for an unreachable rendezvous | pinned | unit/test_rendezvous_reach.py::test_the_wait_for_the_run_is_said_with_the_reason_of_each_address |
| 0.14.10 | GPU-501 | A failed outer start saved a checkpoint of a one-step model | pinned | unit/test_dist_outer.py::test_a_start_that_ends_the_job_says_why_at_once_and_saves_nothing |
| 0.14.10 | GPU-501 | A node dialling the rendezvous logged nothing for 15 minutes | pinned | unit/test_rendezvous_reach.py::test_a_long_wait_for_the_rendezvous_is_said |
| 0.14.9 | GPU-501 | A long transfer logged nothing while the GPU sat idle | pinned | unit/test_transport.py::test_a_long_receive_says_how_far_it_has_got |
| 0.14.9 | — | A starting state still being written was reported lost | pinned | unit/test_dist_outer.py::test_a_source_still_writing_the_state_is_waited_for |
| 0.14.8 | GPU-498 | The bucket write wait was charged as the cost of a save | pinned + property | unit/test_runtime_cadence.py::test_waiting_on_the_bucket_is_not_the_cost_of_a_delta; props/resume.py::test_the_cadence_warning_is_said_once_and_only_when_the_cost_holds (300 seeds) |
| 0.14.8 | — | Adapting to fulls warned as if something was wrong | gap | — |
| 0.14.7 | GPU-488 | A restart within one clock tick tied two metrics segments | pinned | unit/test_metrics.py::test_a_restart_within_one_clock_tick_still_cuts |
| 0.14.7 | GPU-448 | The quickstart warned about a 4 ms handoff | pinned + property | unit/test_runtime_cadence.py::test_the_quickstart_on_windows_says_nothing; props/resume.py::test_the_cadence_warning_is_said_once_and_only_when_the_cost_holds (300 seeds) |
| 0.14.6 | GPU-487 | A fork overwrote a LambdaLR's function with None | pinned | unit/test_keep_hyperparameters.py::test_a_lambda_schedule_keeps_the_scripts_function |
| 0.14.5 | GPU-443 | An old Moonclip in the environment was accepted, not refused | pinned | unit/test_backends.py::test_the_floor_is_the_one_pyproject_declares |
| 0.14.4 | GPU-443 | A silent peer was polled 900 s, then the node trained alone | pinned | unit/test_dist_outer.py::test_a_source_that_stopped_answering_ends_the_job_instead_of_waiting |
| 0.14.4 | GPU-443 | The outer start kept several copies of the saved state | pinned + property | unit/test_memory.py::test_held_on_linux_once; props/data.py::test_state_digest_is_equal_exactly_when_the_bits_are (300 seeds) |
| 0.14.4 | GPU-458 | DataLoader wrappers swallowed the errors that stop a resume | pinned | unit/test_require_resume.py::TestWithADataLoader::test_an_empty_store_stops_the_run_before_any_step |
| 0.14.4 | GPU-459 | An outer loop that never started let the node train alone | pinned | unit/test_dist_outer.py::test_a_silent_peer_is_not_a_reason_to_train_alone |
| 0.14.4 | GPU-469 | A bucket store fell back to torch.save on failure | pinned | unit/test_require_resume.py::test_a_bucket_without_moonclip_is_an_error_and_not_this_machines_disk |
| 0.14.4 | GPU-476 | Optimizer step hooks outlived the run | pinned | unit/test_resume_without_dataloader.py::test_the_hooks_come_off_when_the_run_ends; unit/test_require_resume.py::test_a_resume_that_fails_part_of_the_way_in_stops_the_run |
| 0.14.2 | GPU-436 | A mixture of experts was charted as one block and MFU overcounted | pinned | unit/test_pretraining.py::test_the_work_of_a_histogram_step_does_not_grow_with_the_model |
| 0.13.0 | GPU-422 | A preempted node left no checkpoint in its bucket | pinned | unit/test_backends.py::test_moonclip_is_opened_with_the_window_and_asked_at_every_step |
| 0.13.0 | GPU-422 | The platform was offered steps only the local disk held | pinned + property | unit/test_backends.py::test_with_a_bucket_only_the_steps_it_holds_are_offered; props/resume.py::test_the_checkpoints_offered_are_the_ones_the_bucket_holds (300 seeds) |
| 0.13.0 | GPU-406 | A run that lost a starting node could never take a joiner | pinned + property | unit/test_dist_join.py::test_a_join_gets_in_when_a_starting_node_has_died; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.13.0 | GPU-408 | A run whose starting nodes were all replaced refused joiners | pinned + property | unit/test_dist_join.py::test_a_join_gets_in_when_every_starting_node_has_been_replaced; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.12.0 | GPU-400 | An old Moonclip ran, or the run fell back to torch.save | pinned | unit/test_backends.py::test_an_old_or_unreadable_moonclip_is_refused_not_replaced |
| 0.12.0 | GPU-382 | The checkpoint list had no delta flag and no size | pinned | unit/test_ship.py::test_moonclip_checkpoints_arrive_with_kind_and_size |
| 0.12.0 | GPU-234 | A rejoin over slow rounds always timed out | pinned + property | unit/test_dist_join.py::test_a_join_over_rounds_longer_than_its_deadline_still_gets_in; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.12.0 | GPU-237 | A starting node's number followed arrival, not its place | pinned | unit/test_outer_rendezvous.py::test_a_base_member_takes_its_own_place_whatever_order_it_arrives_in |
| 0.12.0 | GPU-238 | A rendezvous resume falsely warned 'No run_id is set' | pinned | unit/test_runs.py::test_a_resumed_store_names_the_run_without_a_run_id |
| 0.12.0 | GPU-367 | A loop without a DataLoader resumed one batch ahead | pinned + property | unit/test_resume_without_dataloader.py::test_a_run_stopped_after_drawing_its_next_batch_resumes_on_the_same_batches; props/data.py::test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run (120 seeds) |
| 0.12.0 | GPU-367 | The cadence warning fired on one slow handoff | pinned + property | unit/test_runtime_cadence.py::test_one_slow_handoff_among_cheap_ones_says_nothing; props/resume.py::test_the_cadence_warning_is_said_once_and_only_when_the_cost_holds (300 seeds) |
| 0.11.2 | GPU-242 | An unreachable rendezvous took 15 minutes and a generic error | pinned | unit/test_rendezvous_reach.py::test_a_rendezvous_that_never_answers_is_the_machines_being_apart |
| 0.11.0 | GPU-294 | SIGTERM was caught and then ignored on most runs | pinned | unit/test_sigterm_stops.py::test_the_run_stops_at_the_next_iteration_with_a_checkpoint_of_that_step |
| 0.11.0 | GPU-294 | The SIGTERM handler outlived the run | pinned | unit/test_sigterm_stops.py::test_a_run_that_finishes_gives_sigterm_back |
| 0.11.0 | GPU-295 | The README quickstart and train_mlp.py did not run | pinned | dist/test_examples.py::test_the_readme_quickstart_runs_and_resumes |
| 0.10.0 | GPU-279 | A member acknowledged a joiner one boundary late | pinned + property | unit/test_dist_join.py::test_a_member_that_takes_a_joiner_in_has_acknowledged_it_before_it_trains_the_round; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.9.0 | GPU-275 | A resume ran one batch on fresh weights, then overwrote it | pinned + property | unit/test_resume_without_dataloader.py::test_the_step_says_where_the_run_resumed_before_the_first_step; props/data.py::test_a_resume_after_any_batch_reads_exactly_the_rest_of_the_uninterrupted_run (120 seeds) |
| 0.7.8 | GPU-263 | A joiner with 16 ms rounds missed its window | pinned + property | unit/test_dist_join.py::test_a_candidate_still_beating_is_served_however_many_rounds_go_by; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.7.5 | — | `keep_last: 10` kept only Moonclip's five fulls | pinned | unit/test_require_resume.py::test_with_a_full_per_save_keep_last_is_every_snapshot_kept |
| 0.7.5 | GPU-229 | A rendezvous dying during failover was not asked again | pinned + property | unit/test_dist_round.py::test_a_rendezvous_gone_is_asked_once_not_until_it_is_given_up; props/outer.py::test_a_rendezvous_that_is_gone_is_asked_once_and_never_guessed_past (100 seeds) |
| 0.7.4 | — | A second join ended the run for everyone | property | props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.7.0 | GPU-206 | A refused resume still wrote run.json with a new identity | pinned | unit/test_require_resume.py::test_an_empty_store_stops_the_run_before_any_step |
| 0.6.3 | GPU-206 | Checkpoints reached the bucket only when the run closed | pinned | unit/test_require_resume.py::test_with_a_full_per_save_every_save_is_synced |
| 0.6.1 | GPU-193 | Cloudflare refused urllib's user agent as a bot | pinned | unit/test_ship.py::test_it_does_not_call_itself_python_urllib |
| 0.6.1 | GPU-193 | A refused run description stopped all later metrics | pinned | unit/test_ship.py::test_a_refused_run_is_tried_again_not_given_up |
| 0.6.0 | GPU-186 | A node out of an ended run reported the run failed | pinned + property | unit/test_dist_join.py::test_a_run_that_ended_while_this_node_was_out_finishes_the_training; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.6.0 | GPU-186 | Unreachable peers surfaced only as silent rounds | pinned | dist/test_dist_regions_nodes.py::TestWhoIsUnreachable::test_a_live_peer_is_reachable_and_a_closed_one_is_not |
| 0.6.0 | GPU-186 | A joiner waited 15 minutes for members that had left | pinned + property | unit/test_dist_join.py::test_a_run_every_member_has_left_is_not_waited_for; props/membership.py::test_every_join_history_keeps_the_membership_invariants (300 histories) |
| 0.6.0 | GPU-145 | bf16 DeepSpeed optimizer shards were not recognised | pinned | unit/test_interop_foreign.py::test_a_bf16_checkpoint_is_recognised |
| 0.6.0 | GPU-145 | The ZeRO reader lost buffers, frozen and tied weights | pinned | unit/test_interop_zero.py::test_a_tied_parameter_comes_back_under_both_names; unit/test_interop_zero.py::test_buffers_come_from_the_module_as_fp32; unit/test_interop_zero.py::test_frozen_parameters_at_stage_three_are_joined_across_ranks |
| 0.5.0 | — | Non-writing ranks skipped the verdict and called a good save failed | pinned | unit/test_patches.py::test_a_rank_with_nothing_to_write_still_answers_the_verdict |
| 0.5.0 | GPU-159 | ship replaced a bucket address with the local path | pinned | unit/test_ship.py::test_a_store_in_a_bucket_keeps_its_bucket_address |
| 0.4.0 | — | A raised run was recorded as finished | pinned | unit/test_ship.py::test_a_crash_is_not_reported_as_finished |
| 0.4.0 | — | A Windows status.json update failed while being read | pinned | unit/test_runs.py::test_the_status_survives_a_reader_arriving_mid_write |
| 0.3.0 | — | A proposer died after applying its round and stranded peers | property | props/outer.py::test_every_node_that_applies_a_round_applies_the_decided_set (400 seeds) |
| 0.3.0 | GPU-140 | Nodes disagreed on the round set and held two models | pinned + property | dist/test_dist_round_nodes.py::test_a_one_way_timeout_between_live_nodes_does_not_split_the_model; props/outer.py::test_every_node_that_applies_a_round_applies_the_decided_set (400 seeds) |
| 0.3.0 | GPU-142 | A node that could not apply the round stopped instead of rejoining | pinned + property | dist/test_dist_round_nodes.py::test_a_node_that_cannot_compute_its_delta_still_takes_the_others_step; props/outer.py::test_every_node_that_applies_a_round_applies_the_decided_set (400 seeds) |
| 0.3.0 | GPU-136 | `keep_last: 1` left every audit fingerprint null | pinned + property | unit/test_audit.py::test_the_previous_step_is_fingerprinted_before_the_next_save_starts; props/resume.py::test_every_audited_step_keeps_a_fingerprint_whatever_retention_removes (300 seeds) |
| 0.3.0 | GPU-141 | `keep_last: 1` kept the first checkpoint, not the last | pinned | unit/test_audit.py::test_a_moonclip_snapshot_retention_removes_straight_away_was_fingerprinted_first |
| 0.3.0 | GPU-130 | The integration kit called names Ravex had removed | pinned | unit/test_integration_kit_names.py::test_every_ravex_name_the_kit_uses_exists |
| 0.2.0 | GPU-93 | The first audited checkpoint had no fingerprint | property | props/resume.py::test_every_audited_step_keeps_a_fingerprint_whatever_retention_removes (300 seeds) |
| 0.2.0 | GPU-120 | A slow peer was dropped after one 30 s read slice | pinned | dist/test_dist_exchange_nodes.py::test_a_peer_behind_by_longer_than_one_read_slice_is_still_waited_for |
| 0.2.0 | GPU-126 | An elastic regroup crashed without NumPy after the transfer | property | props/data.py::test_broadcast_object_without_numpy_hands_the_source_value_to_every_rank (60 seeds) |
| 0.2.0 | GPU-125 | The preemption channel made independent nodes wait for each other | pinned | unit/test_emergency_checkpoint.py::test_off_by_default_for_a_replicated_job |
| 0.2.0 | GPU-123 | A loop without a DataLoader never closed an outer round | pinned | dist/test_outer_train_loop_nodes.py::test_a_loop_that_hands_over_no_boundary_is_told_so |
| 0.2.0 | GPU-124 | The outer loop never ran on a GPU | pinned | unit/test_dist_outer.py::test_the_outer_state_can_be_kept_off_the_accelerator |
| 0.2.0 | GPU-122 | Rounds compared parameters by order, not by value | pinned + property | unit/test_dist_outer.py::test_the_same_parameters_in_a_different_order_are_the_same_parameters; props/outer.py::test_combine_does_not_depend_on_the_order_of_anything (150 seeds) |
| 0.1.0 | GPU-127 | A returned training function wrote an empty newest checkpoint | pinned | unit/test_final_checkpoint.py::test_the_final_checkpoint_carries_the_weights_and_the_optimizer |
| 0.1.0 | GPU-118 | `outer_save_dtype` made nodes take different outer steps | pinned + property | unit/test_config.py::test_outer_save_dtype_is_off_by_default_and_says_off_three_ways; props/outer.py::test_a_node_averages_its_own_delta_as_its_peers_read_it (6 seeds x 3 dtypes) |
| 0.1.0 | — | A replication round crashed on an install without NumPy | property | props/data.py::test_wire_tensors_are_the_bytes_themselves_without_a_copy (200 seeds) |
| 0.1.0 | — | Every transformer warned about a buffer that cannot drift | property | props/outer.py::test_float_buffers_are_exactly_the_floating_ones_a_checkpoint_carries (200 seeds) |
| 0.1.0 | — | `train_loop(storage={...})` crashed several frames later | property | props/data.py::test_a_storage_section_always_leaves_a_storageconfig_and_names_every_unknown_key (200 seeds) |
| 0.0.5 | — | Torch without NumPy broke the collectives on the resume path | property | props/data.py::test_all_gather_object_without_numpy_hands_every_rank_every_value_bit_for_bit (60 seeds) |
| 0.0.5 | — | A store recovered over the network stayed marked as a copy | pinned | unit/test_dist_replication.py::test_what_came_over_the_wire_is_not_left_marked_as_a_copy |
| 0.0.5 | — | An older torch inferred a wrong global shape for an uneven shard | property | props/data.py::test_the_global_shape_from_local_infers_is_right_exactly_when_the_split_is_even (500 seeds) |
| 0.0.4 | — | Replication sent host bytes over NCCL and never worked on a GPU | pinned | unit/test_dist_multinode.py::test_a_backend_that_cannot_carry_bytes_is_said_out_loud |
| 0.0.4 | — | A bucket backup could not be resumed from | property | props/resume.py::test_an_empty_store_is_refilled_from_the_bucket_and_a_full_one_never (200 seeds) |
| 0.0.4 | — | One rank disabled itself and hung the other seven | pinned | unit/test_patches.py::test_a_broken_backend_costs_the_checkpoint_not_the_run |
| 0.0.4 | — | After a reshuffle every local copy went unused | pinned | unit/test_dist_replication.py::test_a_full_reshuffle_lets_everyone_rebuild_locally |
| 0.0.2 | — | The torchrun launcher started an extra runtime | gap | — |

## Gaps

Two bullets have neither an example pin nor a property. Ranked by how much a
property would have caught the bug (risk times how directly the invariant can
be stated), with the input space, the invariant and the oracle.

### 1. 0.14.8 (no id) - adapting to fulls warned as if something was wrong

"Going on with fulls" was a WARNING, so a run adjusting itself to a slow link
read as a fault.

**Property.** Input: random link costs and adaptation histories
(delta, full, delta). Invariant: WARNING only for a fault; adaptation is INFO.
Oracle: capture records at WARNING and assert none when the backend's reason is
adaptation.

### 2. 0.0.2 (no id) - the torchrun launcher started an extra runtime

The launcher imported torch to parse its own arguments and came through the
autoloader, so an eight-rank run announced nine runtimes.

**Property.** Input: every argv and environment a torchrun launcher sees
(`--nproc_per_node`, `-m`, a script path). Invariant: parsing the launcher
starts no runtime, and exactly one runtime exists per training process.
Oracle: import the entry point in a subprocess and assert no runtime or store
is created; count runtimes across a fake eight-rank launch.

## Arithmetic

| | Count | Share of 94 |
|---|---|---|
| Fixed bullets extracted | 101 | - |
| Excluded (docs, CLI flag, packaging) | 7 | - |
| Catalogued | 94 | 100% |
| Pinned (with or without a property) | 81 | 86.2% |
| With a property | 35 | 37.2% |
| Property and an example pin | 24 | 25.5% |
| Property alone | 11 | 11.7% |
| Gap | 2 | 2.1% |

35 of 94 fixed bullets (37.2%) have a property that would catch the bug on
another input; 59 have none: 57 rest on one example and 2 on nothing. The four
files hold 47 property tests, 8 of them `xfail(strict=True)` counterexamples
that record a failure on the code as it stands.

Coverage is strongest where a bug was a race or an arithmetic rule: membership
(300 histories), the outer round (400 random networks), the resume (400 store
histories) and the placements and config (50-1000 random cases). It is
weakest at process and environment edges: a rank layout, a version floor and a
launcher's argv are each one example, not a property.
