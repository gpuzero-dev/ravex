"""Metrics, pre-training histograms, contamination checks, status records, and shipper threads, extracted from RavexRuntime."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ravex import _runtime as _rt_mod


class TelemetryController:
    """Metrics, pre-training histograms, contamination checks, status records, and shipper threads, extracted from RavexRuntime."""

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime

    def _count_tokens(self, args: Any, kwargs: Any) -> None:
        """Count the tokens of a forward in training, from the ids' shape (GPU-436).

        A forward under ``no_grad`` is an evaluation, whose tokens are no
        training throughput. Only shapes are read: no wait for the GPU.
        """
        try:
            import torch

            if not torch.is_grad_enabled():
                return
            from ravex._pretraining import token_ids

            ids = token_ids(args or (), kwargs)
            if ids is None:
                return
            self._rt._tokens += int(ids.numel())
            self._rt._check_contamination(ids)
            self._rt._samples += int(ids.shape[0]) if ids.dim() > 1 else 1
            self._rt._sequence = int(ids.shape[-1]) if ids.dim() > 0 else None
            self._rt._autocast_dtype = _rt_mod._autocast_dtype(torch, ids.device.type)
            # The forward of a histogram step: its blocks' outputs are charted.
            every = self._rt.config.histograms_every
            if (
                self._rt.config.training_metrics and every > 0
                and (self._rt.registry.step_count + 1) % every == 0
                and not self._rt._activations
            ):
                self._rt._activations_due = True
        except Exception as exc:
            _rt_mod.logger.debug("Could not count the tokens of a forward: %s", exc)

    def _watch_activations(self, model: Any) -> None:
        """Chart the outputs of the first, middle and last block (GPU-436).

        A forward hook per block that does nothing but test a flag, except in
        the forward of a histogram step. Not on a compiled model: a hook that
        sometimes works is a graph that recompiles, which costs more than any
        chart is worth.
        """
        if not self._rt.config.training_metrics or self._rt.config.histograms_every <= 0:
            return
        try:
            from ravex._dist.collectives import unwrap_model
            from ravex._pretraining import _blocks

            if _rt_mod._compiled(model):
                _rt_mod.logger.info("No activation histograms: the model is compiled.")
                return
            name, blocks = _blocks(unwrap_model(model))
            for index in sorted({0, len(blocks) // 2, len(blocks) - 1}) if blocks else []:
                block = blocks[index]
                if _rt_mod._compiled(block):
                    continue
                key = "train/activations/" + ("%s.%d" % (name, index) if name else str(index))
                self._rt._activation_hooks.append(block.register_forward_hook(self._rt._activation_hook(key)))
        except Exception as exc:
            _rt_mod.logger.debug("Could not watch the activations of %s: %s", type(model).__name__, exc)

    def _activation_hook(self, key: str) -> Any:
        def hook(_module: Any, _args: Any, output: Any) -> None:
            if not self._rt._activations_due or key in self._rt._activations:
                return
            tensor = output[0] if isinstance(output, (tuple, list)) and output else output
            dtype = getattr(tensor, "dtype", None)
            if dtype is None or not dtype.is_floating_point:
                return
            from ravex._metrics import _histogram

            try:
                self._rt._activations[key] = _histogram(tensor)
            except Exception as exc:
                _rt_mod.logger.debug("Could not chart %s: %s", key, exc)

        return hook

    def log_metrics(self, values: Dict[str, Any], step: Optional[int] = None) -> None:
        """Queue already-prepared metrics. See `ravex.log_metrics`."""
        if self._rt._metrics is None or not self._rt._enabled:
            return
        from ravex._pretraining import with_perplexity

        # Beside the loss, under the names charts look for (GPU-436).
        values = with_perplexity(values)
        local_step = self._rt.registry.step_count if step is None else int(step)
        if self._rt._round_means is not None:
            # A multi-node run: the model's metrics, averaged over the nodes
            # at the end of the round (GPU-135), on the model's axis - its
            # steps over every node, known only then.
            self._rt._round_means.add(values)
            # And this node's own line, on its own steps (GPU-232). Scalars
            # only: the round's writer already logs one node's histograms on
            # the model's series, and a copy per node is bins nobody compares.
            from ravex._metrics import Scalar

            scalars = {key: value for key, value in values.items() if isinstance(value, Scalar)}
            if scalars:
                self._rt._metrics.log(local_step, scalars)
            return
        self._rt._metrics.log(local_step, values)

    def _open_run_record(self, uploader: Any) -> None:
        """Write `run.json` if this store is new, and say the run is running.

        At the same moment the metrics segment opens, and for the same reason:
        this is the first point where the resume has happened, so the step is
        the real one, and where the process group is up, so rank 0 is known.
        """
        if not _rt_mod.is_main_process():
            return
        try:
            from ravex import __version__
            from ravex._runs import RUN_FILE, STATUS_FILE, ensure_run, read_json, write_status

            directory = self._rt.config.storage.path
            self._rt._run_record_inherited = read_json(_rt_mod.os.path.join(directory, RUN_FILE)) is not None
            self._rt._run_record = ensure_run(
                directory,
                run_id=self._rt.config.run_id,
                name=self._rt.config.name,
                config=self._rt.config,
                parent=self._rt._fork_parent,
                version=__version__,
            )
            self._rt._run_uploader = uploader
            self._rt._upload_store_file(RUN_FILE)
            write_status(
                directory,
                state="running",
                step=self._rt.registry.step_count,
                run_id=self._rt._run_record.get("run_id"),
                extra=self._rt._status_extra(),
            )
            self._rt._upload_store_file(STATUS_FILE)
        except Exception as exc:
            # A run that cannot describe itself still trains. The dashboard is
            # the thing that loses, and it says so by having nothing to show.
            _rt_mod.logger.warning("Cannot record this run: %s", exc)

    def _status_extra(self) -> Optional[Dict[str, Any]]:
        """What ``status.json`` says beyond the state and the step: a resume's
        notice, and where the run stops and how long it has to go (GPU-549).

        ``final_step`` is ``max_steps``, the only end Ravex knows for sure: a
        run that ends with its data or its epochs has none, and says none
        rather than a guess. ``remaining_seconds`` is the steps left times
        this process's pace (:attr:`_step_seconds`), so after a resume or a
        fork it counts only what is left; absent until a step is measured.
        """
        extra: Dict[str, Any] = {}
        if self._rt._resume_notice is not None:
            extra["notice"] = self._rt._resume_notice
        if self._rt.config.max_steps:
            final = int(self._rt.config.max_steps)
            extra["final_step"] = final
            if self._rt._step_seconds is not None:
                extra["remaining_seconds"] = round(max(0, final - self._rt.registry.step_count) * self._rt._step_seconds, 1)
        oom_ctrl = self._rt.__dict__.get("_oom_ctrl")
        if oom_ctrl is not None:
            rungs = oom_ctrl.active_rungs
            if rungs:
                extra["oom_rungs"] = rungs
            if self._rt.exit_state == "failed" and oom_ctrl.failure_report is not None:
                extra["failure"] = oom_ctrl.failure_report
        elif self._rt._oom_state is not None and self._rt._oom_state.rungs:
            extra["oom_rungs"] = list(self._rt._oom_state.rungs)
        return extra or None

    def _record_status(self, state: str) -> None:
        """Overwrite `status.json`. Cheap enough for every checkpoint."""
        if self._rt._run_record is None:
            return
        try:
            from ravex._runs import STATUS_FILE, write_status

            write_status(
                self._rt.config.storage.path,
                state=state,
                step=self._rt.registry.step_count,
                run_id=self._rt._run_record.get("run_id"),
                extra=self._rt._status_extra(),
            )
            self._rt._upload_store_file(STATUS_FILE)
        except Exception as exc:
            _rt_mod.logger.debug("Cannot update the run's status: %s", exc)
        # Not on this thread while the run trains: listing the store waits for
        # the write in flight, and at a checkpoint that is the checkpoint's own.
        # On deepseek-1b a 9.5 GB full held the training loop for the 80 s of
        # its write, every checkpoint (GPU-517). The listing thread sends it
        # instead, woken now; at the end of the run there is no training to
        # hold up, and the last list must be sent before the store closes.
        if state == "running" and self._rt._listing_thread is not None:
            self._rt._listing_now.set()
        else:
            self._rt._ship_checkpoints()

    def _open_shipper(self) -> Any:
        """Start sending this run to the platform's backend, if one is configured.

        Returns the shipper's ``notify``, which takes the same paths the bucket
        uploader does. The first process on each machine also picks up what an
        earlier execution on this store left unsent (GPU-156).
        """
        if not self._rt.config.metrics_endpoint or self._rt._shipper is not None:
            return self._rt._shipper.notify if self._rt._shipper is not None else None
        try:
            from ravex._metrics import _environment_rank
            from ravex._ship import Shipper, describe_store

            path, uri = describe_store(self._rt.config.storage)
            self._rt._shipper = Shipper(
                self._rt.config.metrics_endpoint,
                path,
                token=self._rt.config.metrics_token,
                store_uri=uri,
                recover=(_environment_rank("LOCAL_RANK") or 0) == 0,
            )
            _rt_mod.logger.info("Sending this run to %s", self._rt.config.metrics_endpoint)
        except Exception as exc:
            _rt_mod.logger.warning("Cannot send this run to %s: %s", self._rt.config.metrics_endpoint, exc)
            return None
        self._rt._listing_stop = _rt_mod.threading.Event()
        self._rt._listing_thread = _rt_mod.threading.Thread(
            target=self._rt._keep_listing, args=(self._rt._listing_stop,), name="ravex-checkpoint-list", daemon=True
        )
        self._rt._listing_thread.start()
        return self._rt._shipper.notify

    def _keep_listing(self, stop: _rt_mod.threading.Event) -> None:
        """Send the store's checkpoint list every `LIST_EVERY_SECONDS`.

        The list used to go only with `status.json`, at each `checkpoint_every`
        step. A run that saves a delta at every step, and a full whose write
        finishes minutes after it started, then had checkpoints in its store
        the backend never heard of: on 2026-11-22 a two-node run stopped at
        step 69, before its first step 100, left a complete 9.6 GB full with
        no row, no resume to offer and no way to delete it but the whole run
        (GPU-504). On a thread of its own because the store's listing waits
        for the writes in flight, which can take minutes, and Moonclip lets
        the GIL go while it waits: training is never held up by it. An
        unchanged list is not sent again (`Shipper.checkpoints`).
        """
        while not stop.is_set():
            # At its turn, or sooner when a checkpoint asks (`_record_status`).
            self._rt._listing_now.wait(self._rt.LIST_EVERY_SECONDS)
            self._rt._listing_now.clear()
            if stop.is_set():
                return
            self._rt._ship_checkpoints()

    def _stop_listing(self) -> None:
        """Stop `_keep_listing` and wait for it, before the backend closes."""
        if self._rt._listing_stop is None:
            return
        self._rt._listing_stop.set()
        self._rt._listing_now.set()
        if self._rt._listing_thread is not None and self._rt._listing_thread is not _rt_mod.threading.current_thread():
            self._rt._listing_thread.join()
        self._rt._listing_stop = None
        self._rt._listing_thread = None

    def _ship_checkpoints(self) -> None:
        """Tell the backend which steps the store holds: what a resume can pick."""
        if self._rt._shipper is None or self._rt._backend is None or not _rt_mod.is_main_process():
            return
        try:
            self._rt._shipper.checkpoints(self._rt._backend.known_checkpoints())
        except Exception as exc:
            _rt_mod.logger.debug("Cannot list the checkpoints for the backend: %s", exc)

    def _upload_store_file(self, name: str) -> None:
        uploader = getattr(self._rt, "_run_uploader", None)
        if uploader is None:
            return
        try:
            uploader(name)
        except Exception as exc:
            _rt_mod.logger.debug("Cannot queue %s for the remote store: %s", name, exc)

    def _store_uploader(self) -> Any:
        """What sends a file written beside the checkpoints to the remote store, or None.

        Moonclip's ``sync_prefix`` (GPU-152): the chunk goes up on Moonclip's
        own sync thread, over the S3 client that already carries the
        checkpoints, so there is one set of credentials and one code path
        talking to the bucket. None when the store is local, or when the
        backend cannot do it - and that second case says so, because the
        metrics would then be on a machine a dashboard cannot see.
        """
        if not self._rt.config.storage.is_remote:
            return None
        if not self._rt._ensure_backend():
            return None
        backend = self._rt._backend
        manager = getattr(backend, "_manager", None)
        if manager is None:
            _rt_mod.logger.warning(
                "Metrics stay in %s and do not reach the bucket: the %s cannot "
                "upload them",
                self._rt.config.storage.path,
                type(backend).__name__,
            )
            return None
        sync_prefix = manager.sync_prefix
        root = getattr(backend, "store_root", None)
        if root is None or _rt_mod.os.path.abspath(root) != _rt_mod.os.path.abspath(self._rt.config.storage.path):
            # A per-rank store: the metrics directory is not inside the store
            # Moonclip syncs, and a path relative to one is not to the other.
            _rt_mod.logger.warning(
                "Metrics stay in %s and do not reach the bucket: the store "
                "Moonclip syncs is %s",
                self._rt.config.storage.path,
                root,
            )
            return None
        return sync_prefix

    def _check_contamination(self, ids: Any) -> None:
        """Compare this forward's token ids with the benchmarks' n-grams, on
        one forward every ``contamination_every`` steps (GPU-437). The index
        is read at the first one; a missing or unreadable index is said once
        and the run trains on without the check."""
        if not self._rt.config.contamination_index or not _rt_mod.is_main_process():
            return
        if self._rt._contamination is None:
            from ravex._contamination import Check, read_index

            try:
                index = read_index(self._rt.config.contamination_index, self._rt.config.storage)
            except Exception as exc:
                _rt_mod.logger.warning("No contamination check: %s could not be read (%s)", self._rt.config.contamination_index, exc)
                self._rt._contamination = False
                return
            _rt_mod.logger.info(
                "Checking for contamination against %s (%s), made with the tokenizer %s",
                ", ".join(b["name"] for b in index.benchmarks), self._rt.config.contamination_index, index.tokenizer,
            )
            self._rt._contamination = Check(index, max(1, self._rt.config.contamination_rows))
            if self._rt._pending_contamination is not None:
                self._rt._contamination.load_state_dict(self._rt._pending_contamination)
                self._rt._pending_contamination = None
        if self._rt._contamination is False:
            return
        step = self._rt.registry.step_count
        every = max(1, self._rt.config.contamination_every)
        if step % every == 0 and step != self._rt._contamination_step:
            self._rt._contamination_step = step
            self._rt._contamination.observe(ids)

    def waited_for_data(self, seconds: float) -> None:
        """The loop waited this long for a batch (GPU-522)."""
        self._rt._spent["data_wait"] += seconds

    def _log_step_metrics(self, optimizer: Any) -> None:
        """The learning rates, the time per step and where it went, and the
        compute figures, every `metrics_every` steps."""
        step = self._rt.registry.step_count
        now = _rt_mod.time.perf_counter()
        if self._rt._metrics_mark is None:
            # The time before the first step's end - the start, the resume,
            # the first step's own warm-up - counts as no step's; its tokens
            # are in the model all the same.
            self._rt._goodput.add(now - self._rt._born, now - self._rt._born, self._rt._tokens, self._rt.config.price_per_hour)
            self._rt._metrics_mark = (step, now, self._rt._tokens, self._rt._samples)
            self._rt._spent_mark = dict(self._rt._spent)
            return
        if step % self._rt.config.metrics_every != 0:
            return
        from ravex._metrics import prepare

        mark_step, mark_time, mark_tokens, mark_samples = self._rt._metrics_mark
        self._rt._metrics_mark = (step, now, self._rt._tokens, self._rt._samples)
        spent_mark, self._rt._spent_mark = self._rt._spent_mark, dict(self._rt._spent)
        values: Dict[str, Any] = {}
        if step > mark_step:
            values["train/step_seconds"] = prepare(
                "train/step_seconds", (now - mark_time) / (step - mark_step)
            )
            # A save's block is not the steps' pace: a checkpoint in the window
            # would otherwise push the estimate up for the windows after it.
            pace = max(0.0, now - mark_time - (self._rt._spent["checkpoint"] - spent_mark["checkpoint"])) / (step - mark_step)
            self._rt._step_seconds = pace if self._rt._step_seconds is None else 0.8 * self._rt._step_seconds + 0.2 * pace
            # Where the steps' time went besides the steps: per step, so the
            # three sit on the same scale as train/step_seconds (GPU-522).
            for cause, value in self._rt._spent.items():
                name = "perf/%s_s" % cause
                values[name] = prepare(name, (value - spent_mark[cause]) / (step - mark_step))
        tokens = self._rt._tokens - mark_tokens
        lost = sum(self._rt._spent.values()) - sum(spent_mark.values())
        self._rt._goodput.add(now - mark_time, lost, tokens, self._rt.config.price_per_hour)
        if tokens > 0 and now > mark_time:
            # This process's tokens over its own time: per GPU, with no
            # collective, since each rank feeds its one GPU its own batch.
            from ravex._pretraining import MFU, SAMPLES_PER_SECOND, TFLOPS, TOKENS_PER_SECOND

            rate = tokens / (now - mark_time)
            values[TOKENS_PER_SECOND] = prepare(TOKENS_PER_SECOND, rate)
            values[SAMPLES_PER_SECOND] = prepare(
                SAMPLES_PER_SECOND, (self._rt._samples - mark_samples) / (now - mark_time)
            )
            flops = self._rt._model_flops()
            if flops:
                values[MFU] = prepare(MFU, flops.mfu(rate, self._rt._sequence))
                values[TFLOPS] = prepare(TFLOPS, flops.tflops(rate, self._rt._sequence))
        if self._rt._contamination:
            for name, value in self._rt._contamination.figures().items():
                values[name] = prepare(name, value)
        gpus = int(_rt_mod.os.environ.get("LOCAL_WORLD_SIZE", "1") or 1)
        for name, value in self._rt._goodput.metrics(gpus).items():
            values[name] = prepare(name, value)
        if now - self._rt._goodput_written >= 1.0 and _rt_mod.is_main_process():
            self._rt._goodput_written = now
            try:
                self._rt._goodput.write(self._rt.config.storage.path, step)
            except OSError as exc:
                _rt_mod.logger.debug("Cannot write the goodput file: %s", exc)
        groups = getattr(optimizer, "param_groups", None) or []
        for index, group in enumerate(groups):
            lr = group.get("lr") if isinstance(group, dict) else None
            if lr is None:
                continue
            name = "train/lr" if len(groups) == 1 else "train/lr/group%d" % index
            try:
                values[name] = prepare(name, lr)
            except (TypeError, ValueError):
                continue
        if values:
            self._rt.log_metrics(values, step)

    def _model_flops(self) -> Any:
        """What a token costs the watched models, and the GPU's peak for it (GPU-436).

        Settled once. False off CUDA, on a GPU or a dtype
        :data:`ravex._pretraining.PEAKS` has no peak for, and on a sharded
        model, whose rank holds a fraction of the parameters it would count.
        """
        if self._rt._flops is not None:
            return self._rt._flops
        self._rt._flops = False
        try:
            import torch

            if not torch.cuda.is_available() or self._rt.registry.has_sharded_models():
                return self._rt._flops
            from ravex._dist.collectives import unwrap_model
            from ravex._pretraining import Flops, flops_for, peaks_for

            name = torch.cuda.get_device_name(torch.cuda.current_device())
            peaks = peaks_for(name)
            if peaks is None:
                _rt_mod.logger.info("No MFU: %s is not in Ravex's table of GPU peaks.", name)
                return self._rt._flops
            tf32 = bool(torch.backends.cuda.matmul.allow_tf32) or (
                torch.get_float32_matmul_precision() != "highest"
            )
            models = [m for m in self._rt.registry.models if id(m) in self._rt._iteration_hooks]
            found = [flops_for(unwrap_model(m), peaks, self._rt._autocast_dtype, tf32) for m in models]
            parts = [part for part in found if part is not None]
            if not parts or len(parts) != len(found):
                return self._rt._flops
            per_token = sum(part.per_token for part in parts)
            seconds = sum(part.per_token / part.peak_tflops for part in parts)
            attention = sum(part.attention_per_position for part in parts)
            self._rt._flops = Flops(per_token, attention, per_token / seconds)
        except Exception as exc:
            _rt_mod.logger.debug("Could not work out the model's FLOPs: %s", exc)
        return self._rt._flops

    def note_grad_norm(self, norm: Any) -> None:
        """Keep what ``clip_grad_norm_`` returned, for this step's chart (GPU-274).

        A device tensor, kept as it is: reading it here would wait for the GPU
        inside the script's own call. Bounded, for a script that clips on every
        micro-batch of a long accumulation.
        """
        if self._rt._enabled and self._rt.config.training_metrics and len(self._rt._noted_grad_norms) < 64:
            self._rt._noted_grad_norms.append(norm)

    def _log_training_metrics(self, optimizer: Any) -> None:
        """The gradient norm and the largest parameters' histograms (GPU-274).

        What a script with nothing but the decorator still gets to see about
        its model. Here, after ``optimizer.step()``, because it is the one
        moment Ravex holds the gradients the step used: before the next
        ``zero_grad()``, whenever the script calls it. Only queued device work,
        as for anything logged: the writer thread reads it back.

        Rank 0 only - the other ranks' records are dropped anyway, so they do
        not pay for them. Not on a sharded model: rank 0 holds one shard, a
        norm or a histogram of it would be a fraction of the model presented
        as the whole, and gathering the rest is a collective that this
        rank-0-only path cannot start.

        The norm is the one ``clip_grad_norm_`` returned in this step when the
        script clipped: taken before the clip, it says how large the gradients
        were, where one measured here would read ``max_norm`` on every step
        that clipped. Measured on the gradients when the script did not clip.
        """
        noted, self._rt._noted_grad_norms = self._rt._noted_grad_norms, []
        if not self._rt.config.training_metrics:
            return
        step = self._rt.registry.step_count
        norm_due = step % self._rt.config.metrics_every == 0
        every = self._rt.config.histograms_every
        histograms_due = every > 0 and step % every == 0
        if not (norm_due or histograms_due):
            return
        samples, self._rt._update_samples = self._rt._update_samples, []
        activations, self._rt._activations = self._rt._activations, {}
        self._rt._activations_due = False
        if not self._rt._training_metrics_applies():
            return
        from ravex._metrics import combined_norm, grad_norm, parameter_histograms, prepare, update_ratios

        values: Dict[str, Any] = {}
        try:
            if norm_due:
                norm = combined_norm(noted) if noted else grad_norm(optimizer)
                if norm is not None:
                    values["train/grad_norm"] = prepare("train/grad_norm", norm)
            if histograms_due:
                values.update(parameter_histograms(self._rt._charted(optimizer)))
                values.update(update_ratios(samples))
                values.update(activations)
        except Exception as exc:
            # A chart missing a point is the whole cost; the step went through.
            _rt_mod.logger.debug("Could not take the training metrics at step %d: %s", step, exc)
            return
        if values:
            self._rt.log_metrics(values, step)

    def _training_metrics_applies(self) -> bool:
        """Whether this process takes the training metrics, settled once (GPU-274)."""
        if self._rt._training_metrics_apply is None:
            from ravex._dist.collectives import get_rank

            sharded = self._rt.registry.has_sharded_models()
            if sharded:
                _rt_mod.logger.info(
                    "No automatic gradient norm or parameter histograms: the "
                    "model is sharded, and this rank holds only its shard."
                )
            self._rt._training_metrics_apply = get_rank() == 0 and not sharded
        return self._rt._training_metrics_apply

    def _charted(self, optimizer: Any) -> List[Tuple[str, Any]]:
        """The parameters charted per layer that ``optimizer`` steps (GPU-436), in the models' names."""
        from ravex._dist.collectives import unwrap_model
        from ravex._pretraining import layer_parameters

        stepped = {
            id(param)
            for group in getattr(optimizer, "param_groups", None) or []
            for param in group.get("params", [])
        }
        models = self._rt.registry.models
        out: List[Tuple[str, Any]] = []
        for index, model in enumerate(models):
            chosen = self._rt._layer_params.get(id(model))
            if chosen is None:
                try:
                    chosen = layer_parameters(unwrap_model(model))
                except Exception as exc:
                    _rt_mod.logger.debug("Could not choose the layers of %s: %s", type(model).__name__, exc)
                    chosen = []
                self._rt._layer_params[id(model)] = chosen
            prefix = "" if len(models) == 1 else "model%d." % index
            out.extend((prefix + name, param) for name, param in chosen if id(param) in stepped)
        return out

    def before_step(self, optimizer: Any) -> None:
        """Before a histogram step's ``optimizer.step()``: sample the charted weights (GPU-436).

        The update-to-weight ratio needs the weights before the step and
        after: a strided copy of a few thousand elements of each charted
        parameter, on the device, and only on the steps that chart.
        """
        if not self._rt._enabled or self._rt._restoring or self._rt._metrics is None or not self._rt.config.training_metrics:
            return
        if self._rt._leader_optimizer_id is not None and id(optimizer) != self._rt._leader_optimizer_id:
            return
        every = self._rt.config.histograms_every
        if every <= 0 or (self._rt.registry.step_count + 1) % every != 0:
            return
        try:
            if not self._rt._training_metrics_applies():
                return
            from ravex._metrics import update_sample

            self._rt._update_samples = [
                (name, param, update_sample(param)) for name, param in self._rt._charted(optimizer)
            ]
        except Exception as exc:
            _rt_mod.logger.debug("Could not sample the weights before a step: %s", exc)
            self._rt._update_samples = []

