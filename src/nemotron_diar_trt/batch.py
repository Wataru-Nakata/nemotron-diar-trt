"""Padded, batched streaming: every step of every recording is one of a few fixed-shape CUDA graphs.

A step's control flow depends on the state's shape alone (cache / FIFO lengths, compressed or not, left
context), and with the default settings there are two such kinds: a recording's first step and all others.
Steps at the end of a recording, with a shorter chunk or right context, are the same step with zero-padded
features and a shorter valid length: the encoder masks the padding, and the last step's state update, whose
result is never read, does no harm. So steps of different recordings, at different positions, run together:

* Twice as many recordings as the batch size are under way, so that there are rows for full steps while some
  recordings end and others start. Each owns a slot, a row of the state banks (one bank per kind). A graph
  gathers its rows from its kind's bank, runs the step and scatters the new state into the next kind's bank.
* Each round runs one kind, on up to a batch of the rows that wait for it: a full step if there is one, else
  first steps, else what is left, padded with a spare slot to the next batch size the encoder has (powers of
  two).
* Outputs go to the host through a ring of pinned buffers; a thread splits them by recording and makes the
  turns, while the main thread queues the next steps.

Rows do not see each other; batch sizes differ in kernels and so in rounding.
"""

from __future__ import annotations

import collections
import gc
import math
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

import numpy as np
import torch

from .config import StreamingConfig
from .features import FeatureReader
from .modeling import SortformerModel
from .streaming import Encode, StreamingState, chunk_plan, stream_step, torch_encode


@dataclass(frozen=True)
class Kind:
    """What a step's control flow depends on."""

    spkcache: int = 0
    fifo: int = 0
    compressed: bool = False
    left: int = 0  # left context, encoder frames


@dataclass
class _Recording:
    reader: FeatureReader
    plan: list[tuple[int, int, int, int]]
    probs: np.ndarray
    result: Future
    slot: int
    step: int = 0
    kind: Kind = field(default_factory=Kind)


class _Bank:
    """The states of one kind: a row per slot and a spare one for padding rows."""

    def __init__(self, kind: Kind, rows: int, d_model: int, n_spk: int, device):
        self.spkcache = torch.zeros(rows, kind.spkcache, d_model, device=device)
        self.fifo = torch.zeros(rows, kind.fifo, d_model, device=device)
        self.preds = torch.zeros(rows, kind.spkcache, n_spk, device=device) if kind.compressed else None


class _Step:
    """One kind at one batch size: static inputs, the step, and its CUDA graph from the second call on."""

    def __init__(self, owner: BatchStreamer, kind: Kind, batch: int):
        cfg, sc, device = owner.model.cfg, owner.sc, owner.device
        self.owner, self.kind, self.batch = owner, kind, batch
        frames = (kind.left + sc.chunk_len + sc.chunk_right_context) * cfg.subsampling
        self.chunk = torch.zeros(batch, frames, cfg.n_mels, device=device)
        self.filled = [0] * batch  # frames of each row that may be non-zero
        self.index = torch.zeros(2, batch, dtype=torch.long, device=device)  # slots; valid sequence lengths
        self.out = torch.empty(batch, sc.chunk_len * cfg.upsample, cfg.n_spk, device=device)
        self.graph = None
        self.calls = 0

    def run(self):
        o, kind = self.owner, self.kind
        slots, lengths = self.index[0], self.index[1].int()
        bank = o.bank(kind)
        state = StreamingState(bank.spkcache.index_select(0, slots), bank.fifo.index_select(0, slots),
                               bank.preds.index_select(0, slots) if kind.compressed else None, kind.compressed)
        state, out, _ = stream_step(o.model, o.encode, state, self.chunk, kind.left, o.sc.chunk_right_context, o.sc,
                                    seq_lengths=lengths, pad_to=o.pad_to)
        to = o.bank(o.next_kind(kind))
        to.spkcache.index_copy_(0, slots, state.spkcache)
        to.fifo.index_copy_(0, slots, state.fifo)
        if to.preds is not None:
            to.preds.index_copy_(0, slots, state.spkcache_preds)
        self.out.copy_(out)

    def capture(self):
        o, encode = self.owner, self.owner.encode
        graph_mode = hasattr(encode, "graph_mode")  # TrtEncoder: an execution context for this graph alone
        if graph_mode:
            encode.graph_mode = ("graph", self.kind)
        # The bank rows this step writes can be rows it reads (the steady kind follows itself), so the warm-up,
        # which torch.cuda.graph asks for, must not count: run it on the spare slot.
        index = self.index.clone()
        self.index[0].fill_(o.slots)
        # No garbage collection meanwhile: destroying the graphs of a dropped Diarizer invalidates the capture.
        collecting = gc.isenabled()
        gc.disable()
        try:
            self.run()
            torch.cuda.current_stream().synchronize()
            graph = torch.cuda.CUDAGraph()
            # thread_local: the default mode lets an allocation on another thread (the upload of the next
            # audio) invalidate the capture.
            with torch.cuda.graph(graph, pool=o.pool, stream=torch.cuda.current_stream(),
                                  capture_error_mode="thread_local"):
                self.run()
        finally:
            if collecting:
                gc.enable()
            if graph_mode:
                encode.graph_mode = None
        o.pool = o.pool or graph.pool()  # shared: every graph writes its results to buffers outside the pool
        self.index.copy_(index)
        self.graph = graph

    def __call__(self) -> str:
        self.calls += 1
        if self.graph is None and self.owner.use_graphs and self.calls > 1:
            self.capture()
        if self.graph is None:
            self.run()
            return "eager"
        self.graph.replay()
        return "graph"


class BatchStreamer:
    """Runs recordings through padded steps, up to `batch` rows at a time (sizes: powers of two up to it), with
    `slots` recordings under way (default: twice the batch).

    time_steps: record (kind of launch, rows, seconds) per step in `step_times` (synchronizes; for profiling).
    """

    def __init__(self, model: SortformerModel, sc: StreamingConfig, encode: Encode | None = None, pad_to: int = 0,
                 batch: int = 1, graphs: bool = True, host_buffers: int = 6, slots: int | None = None):
        self.model, self.sc, self.batch = model, sc, batch
        self.slots = slots or (2 * batch if batch > 1 else 1)  # recordings under way
        self.encode = encode or torch_encode(model)
        longest = sc.spkcache_len + sc.fifo_len + sc.chunk_left_context + sc.chunk_len + sc.chunk_right_context
        self.pad_to = pad_to or longest
        self.device = model.frontend.window.device
        self.use_graphs = graphs
        self.sizes = batch_sizes(batch)
        self.pool = None
        self.steps: dict[tuple[Kind, int], _Step] = {}
        self.banks: dict[Kind, _Bank] = {}
        self.following: dict[Kind, Kind] = {}
        self.host = collections.deque(
            (torch.empty(batch, sc.chunk_len * model.cfg.upsample, model.cfg.n_spk, pin_memory=True),
             torch.empty(2, batch, dtype=torch.long, pin_memory=True)) for _ in range(host_buffers))
        self.host_free = threading.Semaphore(host_buffers)
        self.finisher = ThreadPoolExecutor(1, "nemotron-diar-finish")
        self.time_steps = False
        self.step_times: list[tuple[str, int, float]] = []

    @property
    def graphs(self) -> dict:
        return {k: s.graph for k, s in self.steps.items() if s.graph is not None}

    def bank(self, kind: Kind) -> _Bank:
        if kind not in self.banks:
            cfg = self.model.cfg
            self.banks[kind] = _Bank(kind, self.slots + 1, cfg.d_model, cfg.n_spk, self.device)
        return self.banks[kind]

    def next_kind(self, kind: Kind) -> Kind:
        """The kind after a full step of `kind` (streaming.streaming_update's shapes)."""
        if kind not in self.following:
            sc, n = self.sc, self.sc.chunk_len
            s, f, compressed = kind.spkcache, kind.fifo + n, kind.compressed
            if f > sc.fifo_len:
                pop = min(max(sc.spkcache_update_period, f - sc.fifo_len), f)
                s, f = s + pop, f - pop
                if s > sc.spkcache_len:
                    s, compressed = sc.spkcache_len, True
            self.following[kind] = Kind(s, f, compressed, min(sc.chunk_left_context, kind.left + n))
        return self.following[kind]

    @torch.no_grad()
    def run(self, readers: Iterable[FeatureReader], finish: Callable[[np.ndarray], object]) -> Iterator[Future]:
        """A future of finish(probabilities [frames, n_spk]) per reader, in their order, yielded when the
        recording has been read from `readers` and all its steps are queued. finish runs on a thread."""
        cfg = self.model.cfg
        source = iter(readers)
        free = list(range(self.slots))[::-1]
        active: list[_Recording] = []
        order: collections.deque[_Recording | Future] = collections.deque()
        more = True
        while True:
            while more and free:
                reader = next(source, None)
                if reader is None:
                    more = False
                    break
                probs = np.empty((reader.n_frames, cfg.n_spk), np.float32)
                plan = chunk_plan(reader.n_frames, self.sc, cfg.subsampling)
                rec = _Recording(reader, plan, probs, Future(), -1)
                order.append(rec)
                if plan:
                    rec.slot = free.pop()
                    active.append(rec)
                else:
                    rec.result.set_result(finish(probs))
            while order and order[0].step == len(order[0].plan):
                yield order.popleft().result
            if not active:
                if more:
                    continue
                return
            for rec in self._round(active, finish):
                active.remove(rec)
                free.append(rec.slot)

    def _round(self, active: list[_Recording], finish) -> list[_Recording]:
        """One step of one kind; returns the recordings it finished."""
        waiting: dict[Kind, list[_Recording]] = {}
        for rec in active:
            waiting.setdefault(rec.kind, []).append(rec)
        kind = max(waiting, key=lambda k: len(waiting[k]))
        if len(waiting[kind]) < self.batch and Kind() in waiting:  # no full step: new recordings make one
            kind = Kind()
        rows = waiting[kind][:self.batch]
        size = next(s for s in self.sizes if s >= len(rows))
        step = self.steps.get((kind, size))
        if step is None:
            step = self.steps[kind, size] = _Step(self, kind, size)
        if self.time_steps:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        factor = self.model.cfg.subsampling
        self.host_free.acquire()
        host, index = self.host.popleft()
        index[0].fill_(self.slots)
        index[1].fill_(1)
        spans = []
        for r, rec in enumerate(rows):
            stt, end, left, right = rec.plan[rec.step]
            m = end + right - stt + left
            rec.reader.copy_to(step.chunk[r, :m], stt - left, end + right)
            if step.filled[r] > m:
                step.chunk[r, m:step.filled[r]].zero_()
            step.filled[r] = m
            index[0, r] = rec.slot
            index[1, r] = kind.spkcache + kind.fifo + math.ceil(m / factor)
            rec.step += 1
            spans.append((rec, stt, end, rec.step == len(rec.plan)))
            rec.kind = self.next_kind(kind)
        step.index.copy_(index[:, :size], non_blocking=True)
        launch = step()
        host[:size].copy_(step.out, non_blocking=True)
        done = torch.cuda.current_stream().record_event()
        self.finisher.submit(self._collect, host, index, done, spans, finish)
        if self.time_steps:
            torch.cuda.synchronize()
            self.step_times.append((f"{launch}/{size}/{kind.spkcache}", len(rows), time.perf_counter() - t0))
        return [rec for rec, _, _, last in spans if last]

    def _collect(self, host, index, done, spans, finish):
        try:
            done.synchronize()
            out = host.numpy()
            for r, (rec, stt, end, _) in enumerate(spans):
                rec.probs[stt:end] = out[r, :end - stt]
        except BaseException as e:  # noqa: BLE001 - goes to whoever waits for the results
            for rec, *_ in spans:
                if not rec.result.done():
                    rec.result.set_exception(e)
        finally:
            self.host.append((host, index))
            self.host_free.release()
        for rec, _, _, last in spans:
            if last and not rec.result.done():
                try:
                    rec.result.set_result(finish(rec.probs))
                except BaseException as e:  # noqa: BLE001
                    rec.result.set_exception(e)


def batch_sizes(batch: int) -> list[int]:
    """Powers of two below `batch`, and `batch`."""
    if batch < 1:
        raise ValueError("the batch size must be positive")
    return [1 << i for i in range(batch.bit_length()) if 1 << i < batch] + [batch]
