"""Mel features of whole recordings, computed in pieces for long inputs."""

from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor

import torch

from .modeling import MelFrontend

# Inputs longer than this get their features in pieces, with enough context that each piece's frames equal
# the whole-signal ones: NeMo's single STFT over a 12-20 h recording needs tens of GiB.
FEATURE_CHUNK_SAMPLES = 600 * 16000


def _samples(frontend: MelFrontend, n: int, start: int, chunk: int) -> tuple[int, int]:
    """The samples read for the piece that starts at sample `start` of `n`: `chunk` samples and
    (n_fft // 2 // hop + 2) hops of context on both sides."""
    hop = frontend.cfg.hop_length
    context = (frontend.cfg.n_fft // 2 // hop + 2) * hop
    return max(0, start - context), min(n, min(n, start + chunk) + context)


def _piece(frontend: MelFrontend, x: torch.Tensor, n: int, start: int, chunk: int) -> torch.Tensor:
    """Features [n_mels, frames] of the piece starting at sample `start`; x: its samples (see _samples), on the
    frontend's device."""
    hop = frontend.cfg.hop_length
    feats, _ = frontend(x[None], torch.tensor([x.shape[0]], device=x.device))
    first = (start - _samples(frontend, n, start, chunk)[0]) // hop
    stop = min(n, start + chunk)
    count = (stop - start) // hop if stop < n else n_feature_frames(frontend, n) - start // hop
    return feats[0, :, first:first + count]


def n_feature_frames(frontend: MelFrontend, n: int) -> int:
    return int(frontend.seq_len(torch.tensor([n]))[0])


def _check_chunk(frontend: MelFrontend, n: int, chunk: int):
    if n > chunk and chunk % frontend.cfg.hop_length:
        raise ValueError(f"chunk ({chunk}) must be a multiple of the hop ({frontend.cfg.hop_length})")


@torch.no_grad()
def compute_features(frontend: MelFrontend, audio: torch.Tensor,
                     chunk: int = FEATURE_CHUNK_SAMPLES) -> torch.Tensor:
    """audio [N] float32 (any device; pieces are moved to the frontend's device) -> features [n_mels, N // hop]."""
    device, n = frontend.window.device, int(audio.shape[0])
    _check_chunk(frontend, n, chunk)
    pieces = []
    for start in range(0, max(n, 1), chunk):
        a, b = _samples(frontend, n, start, chunk)
        pieces.append(_piece(frontend, audio[a:b].to(device, torch.float32), n, start, chunk))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)


class Uploader:
    """Copies audio to the GPU through a few pinned buffers, on a thread and a stream of its own."""

    def __init__(self, device: torch.device, buffers: int = 3):
        self.device = device
        self.pool = ThreadPoolExecutor(1, "nemotron-diar-upload")
        self.stream = torch.cuda.Stream(device)
        self.free = collections.deque((None, None) for _ in range(buffers))  # (pinned buffer, its last copy)

    def submit(self, audio: torch.Tensor):
        """Call the returned function for (the audio on the GPU, the event of its copy)."""
        # Through a list and not as the future's result, which the thread still refers to for a moment after it
        # is set: if the thread dropped the last reference, it would free the tensor, and with that record an
        # event on the streams that used it, in the middle of a CUDA graph capture on such a stream.
        box = []
        copy = self.pool.submit(self._copy, audio, box)

        def result():
            copy.result()
            return box.pop()

        return result

    def _copy(self, audio: torch.Tensor, box: list):
        n = audio.shape[0]
        pinned, done = self.free.popleft()
        try:
            if done is not None:
                done.synchronize()
            if pinned is None or pinned.shape[0] < n:
                pinned = torch.empty(n, dtype=torch.float32, pin_memory=True)
            pinned[:n].copy_(audio)
            with torch.cuda.stream(self.stream):
                x = pinned[:n].to(self.device, non_blocking=True)
                done = self.stream.record_event()
            box.append((x, done))
        finally:
            self.free.append((pinned, done))


class FeatureReader:
    """Frames of one recording on demand: pieces are uploaded one ahead and computed when first read, and only
    the pieces a step can still read are kept (a 5 h recording's features are 0.9 GB)."""

    def __init__(self, frontend: MelFrontend, audio: torch.Tensor, uploader: Uploader,
                 chunk: int = FEATURE_CHUNK_SAMPLES):
        self.frontend, self.audio, self.uploader, self.chunk = frontend, audio, uploader, chunk
        self.n = int(audio.shape[0])
        _check_chunk(frontend, self.n, chunk)
        self.n_frames = n_feature_frames(frontend, self.n)
        self.per_piece = chunk // frontend.cfg.hop_length if self.n > chunk else max(self.n_frames, 1)
        self.uploads: dict[int, object] = {}
        self.pieces: dict[int, torch.Tensor] = {}
        if self.n_frames:
            self._upload(0)

    def _upload(self, k: int):
        if k not in self.uploads and k * self.per_piece < self.n_frames:
            a, b = _samples(self.frontend, self.n, k * self.chunk, self.chunk)
            x = self.audio[a:b]
            self.uploads[k] = x if x.is_cuda else self.uploader.submit(x)

    def _get(self, k: int) -> torch.Tensor:
        if k not in self.pieces:
            self._upload(k)
            x = self.uploads.pop(k)
            if not isinstance(x, torch.Tensor):
                x, done = x()
                stream = torch.cuda.current_stream()
                stream.wait_event(done)
                x.record_stream(stream)
            self._upload(k + 1)
            x = x.to(self.frontend.window.device, torch.float32)
            self.pieces[k] = _piece(self.frontend, x, self.n, k * self.chunk, self.chunk)
            for old in [p for p in self.pieces if p < k - 1]:
                del self.pieces[old]
        return self.pieces[k]

    def copy_to(self, out: torch.Tensor, start: int, end: int):
        """out [end - start, n_mels] = frames start .. end - 1."""
        at = start
        while at < end:
            k = at // self.per_piece
            stop = min(end, (k + 1) * self.per_piece)
            piece = self._get(k)[:, at - k * self.per_piece:stop - k * self.per_piece]
            out[at - start:stop - start].copy_(piece.t(), non_blocking=True)
            at = stop
