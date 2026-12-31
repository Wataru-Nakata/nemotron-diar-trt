"""Public API: `Diarizer.from_pretrained(...).diarize(audio) -> Result`."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np
import torch

from .batch import BatchStreamer, batch_sizes
from .checkpoint import DEFAULT_REPO, cache_dir, load_model, resolve_nemo
from .config import StreamingConfig
from .features import FEATURE_CHUNK_SAMPLES, FeatureReader, Uploader, compute_features
from .modeling import SortformerModel
from .postprocess import Turn, turns_from_probs
from .runtime import GraphStreamer
from .streaming import stream_features

log = logging.getLogger("nemotron_diar_trt")


@dataclass
class Result:
    probs: np.ndarray  # [frames, n_spk] float32 speaker probabilities, one frame per `frame_seconds`
    turns: list[Turn]  # grouped by speaker index, time order within a speaker (NeMo's order)
    frame_seconds: float

    @property
    def lines(self) -> list[str]:
        """NeMo's `diarize()` strings: "start end speaker_k"."""
        return [t.line() for t in self.turns]


def read_audio(path: str | os.PathLike, sample_rate: int = 16000) -> np.ndarray:
    """Mono float32 (channel mean), which must already be at `sample_rate`."""
    import soundfile as sf

    wav, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if sr != sample_rate:
        raise ValueError(f"{path}: {sr} Hz; resample to {sample_rate} Hz first")
    return wav.mean(axis=1)


class Diarizer:
    def __init__(self, model: SortformerModel, streaming: StreamingConfig | None = None, encode=None,
                 nemo_compat: bool = False, graphs: bool = True, pad_to: int | None = None, batch_size: int = 1):
        """pad_to: pad every step to this many encoder frames, which batches need (None: exact lengths, one
        recording at a time)."""
        if batch_size > 1 and pad_to is None:
            raise ValueError("batches need padded steps")
        self.model = model
        self.streaming = streaming or StreamingConfig()
        if nemo_compat:
            self.streaming = replace(self.streaming, refresh_cache=False)
        self.encode = encode  # None: torch
        self.nemo_compat = nemo_compat
        self.batch_size = batch_size
        self.feature_chunk = FEATURE_CHUNK_SAMPLES
        self.streamer = None
        self.stream = None
        self.uploader = None
        if self.device.type == "cuda":
            self.stream = torch.cuda.Stream(self.device)  # TensorRT synchronizes more on the default stream
            if graphs and pad_to is not None:
                self.uploader = Uploader(self.device)
                self.streamer = BatchStreamer(model, self.streaming, encode, pad_to, batch_size)
            elif graphs:
                self.streamer = GraphStreamer(model, self.streaming, encode)

    @classmethod
    def from_pretrained(cls, path_or_repo: str | os.PathLike = DEFAULT_REPO, backend: str = "trt",
                        dtype: str = "float32", device: str = "cuda", streaming: StreamingConfig | None = None,
                        nemo_compat: bool = False, revision: str | None = None, attention: str = "sdpa",
                        graphs: bool = True, rebuild: bool = False, engine_head: bool | None = None,
                        pad: bool | None = None, batch_size: int = 1,
                        engine_attention: str | None = None) -> Diarizer:
        """backend "trt" (default: TensorRT encoder in `dtype`, engine built on first use and cached under
        cache_dir()) or "torch" (fp32 with attention "sdpa" or NeMo's "flex"). The TensorRT encoder defaults to
        float32; "tf32" (fp32 with TF32 matrix products) and "float16" are faster and can change the selected
        frames and subsequent turns (README "Precision"). batch_size: recordings that diarize_batch runs
        together. engine_head: the head inside the engine (default for float16 / bfloat16) or in torch fp32
        (default for the others: the head's conv then runs in TF32 as in NeMo). engine_attention: "trt" or
        "wgmma" (attn_plugin; fp16 / TF32 on Hopper; default: where it can be built). graphs=False runs the
        eager loop. pad: pad every step to the longest sequence, so the encoder sees one shape (default: on for
        TensorRT and for batches, off for torch, whose steps then match NeMo's shapes exactly).
        StreamingConfig(refresh_cache=False) selects the original speaker cache. nemo_compat=True also selects
        that cache in addition to matching NeMo's turn formatting."""
        path = resolve_nemo(path_or_repo, revision)
        model = load_model(path, device=device)
        model.encoder.attention = attention
        streaming = streaming or StreamingConfig()
        from .trt import max_seq_len

        encode, n = None, max_seq_len(streaming)
        if pad is None:
            pad = backend == "trt" or batch_size > 1
        if backend == "trt":
            from . import attn_plugin
            from .trt import BuildOptions, TrtEncoder, ensure_engine

            if engine_head is None:
                engine_head = dtype not in ("float32", "tf32")
            if engine_attention is None:
                reason = "" if dtype in ("float16", "tf32") else "not for this dtype"
                reason = reason or attn_plugin.unavailable()
                engine_attention = "trt" if reason else "wgmma"
                if reason and dtype in ("float16", "tf32"):
                    log.warning("engine without the wgmma attention kernel (slower): %s", reason)
            elif engine_attention == "wgmma" and dtype not in ("float16", "tf32"):
                raise ValueError(f"wgmma has no {dtype} form here")
            sizes = batch_sizes(batch_size)
            opts = BuildOptions(dtype="float32" if dtype == "tf32" else dtype, tf32=dtype == "tf32", head=engine_head,
                                max_len=n, batches=",".join(map(str, sizes)), static=pad and graphs,
                                attention=engine_attention, fast_gelu=dtype == "float16")
            engine = ensure_engine(model, f"{path.stem}-{path.stat().st_size}", opts, cache_dir(), rebuild)
            encode = TrtEncoder(engine, model.cfg.upsample, model.cfg.n_spk, None if engine_head else model.head,
                                sizes)
        elif backend != "torch":
            raise ValueError(f"backend must be 'trt' or 'torch', not {backend!r}")
        return cls(model, streaming, encode, nemo_compat, graphs, n if pad else None, batch_size)

    @property
    def device(self) -> torch.device:
        return self.model.frontend.window.device

    def _samples(self, audio) -> torch.Tensor:
        if isinstance(audio, (str, os.PathLike)):
            audio = read_audio(audio, self.model.cfg.sample_rate)
        return torch.as_tensor(np.asarray(audio, np.float32) if not isinstance(audio, torch.Tensor) else audio)

    def _result(self, probs: np.ndarray) -> Result:
        frame = self.model.cfg.frame_seconds
        return Result(probs, turns_from_probs(probs, frame, self.streaming.threshold, self.nemo_compat), frame)

    def _run(self, audios: Iterable, finish) -> Iterator:
        """finish(probabilities) per audio, in order (BatchStreamer)."""
        def readers(pool):
            waiting, source = [], iter(audios)
            while True:
                while len(waiting) < max(2, self.batch_size // 2):  # files are read ahead, on threads
                    audio = next(source, None)
                    if audio is None:
                        break
                    waiting.append(pool.submit(self._samples, audio))
                if not waiting:
                    return
                yield FeatureReader(self.model.frontend, waiting.pop(0).result(), self.uploader, self.feature_chunk)

        with ThreadPoolExecutor(4, "nemotron-diar-read") as pool:
            source = self.streamer.run(readers(pool), finish)
            while True:
                with torch.no_grad(), torch.cuda.stream(self.stream):  # not held while the caller has control
                    future = next(source, None)
                if future is None:
                    return
                yield future

    @torch.no_grad()
    def probabilities(self, audio) -> np.ndarray:
        """audio: 16 kHz mono float32 samples (array / tensor) or a path -> [frames, n_spk] float32."""
        if isinstance(self.streamer, BatchStreamer):
            return [f.result() for f in self._run([audio], lambda p: p)][0]
        audio = self._samples(audio)
        with contextlib.nullcontext() if self.stream is None else torch.cuda.stream(self.stream):
            feats = compute_features(self.model.frontend, audio, self.feature_chunk)
            if self.streamer is not None:
                return self.streamer(feats).cpu().numpy()
            lengths = torch.tensor([feats.shape[1]], device=self.device)
            out = stream_features(self.model, feats[None], lengths, self.streaming, encode=self.encode)
            return out[0].float().cpu().numpy()

    def diarize(self, audio) -> Result:
        return self._result(self.probabilities(audio))

    def diarize_batch(self, audios: Iterable) -> Iterator[Result]:
        """Results of many recordings (paths, arrays or tensors, as in diarize), in their order, up to
        `batch_size` running together; as many again are under way, so that batches stay full. `audios` is read
        as recordings end, so it may be a generator."""
        if not isinstance(self.streamer, BatchStreamer):
            yield from map(self.diarize, audios)
            return
        for future in self._run(audios, self._result):
            yield future.result()
