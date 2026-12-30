# nemotron-diar-trt

This package runs the streaming Sortformer speaker diarizer [`nvidia/Nemotron-3-Diarization`](https://huggingface.co/nvidia/Nemotron-3-Diarization)
(8 speakers, 10 ms output frames) quickly:
* **No NeMo dependency**: a plain-PyTorch reimplementation loads the official `.nemo` weights with `strict=True`.
* **TensorRT**: the encoder runs as a TensorRT engine, built on first use and cached.
* **CUDA graphs**: each steady streaming step is one graph replay.

On public benchmarks, fp32 with the original cache (`nemo_compat=True`) gave NeMo's turns on 479 of 504
recordings. Against NeMo's own compiled bf16 inference on the same H200, fp16 is 1.9-2.0 times as fast one
recording at a time and on batches of unequal recordings, and 1.26 times on large batches of equal length (see
"Speed against compiled NeMo").

```bash
pip install git+https://github.com/Wataru-Nakata/nemotron-diar-trt     # torch >= 2.10, TensorRT >= 10.16
```

```python
from nemotron_diar_trt import Diarizer, StreamingConfig

d = Diarizer.from_pretrained("nvidia/Nemotron-3-Diarization")   # or a .nemo file / its directory
r = d.diarize("meeting.wav")       # 16 kHz audio file, or a float32 numpy array / tensor of 16 kHz samples
r.probs                            # [frames, 8] float32 speaker probabilities, 10 ms per frame
r.turns                            # [Turn(start, end, speaker)], grouped by speaker, then by time
r.lines                            # NeMo's diarize() strings: "start end speaker_k"

Diarizer.from_pretrained(..., dtype="float16")      # ~3x faster again; turns differ from NeMo's in a few % of frames
Diarizer.from_pretrained(..., dtype="tf32")         # fp32 with TF32 matrix products: between the two in speed
Diarizer.from_pretrained(..., backend="torch")      # no TensorRT: fp32 PyTorch (+ CUDA graphs)
Diarizer.from_pretrained(..., streaming=StreamingConfig(refresh_cache=False))  # original cache
Diarizer.from_pretrained(..., nemo_compat=True)     # original cache and NeMo's timestamp handling
```

```bash
nemotron-diar-trt diarize a.wav b.wav             # or: python -m nemotron_diar_trt.cli diarize --model x.nemo a.wav
```

**Many recordings**: `diarize_batch` runs up to `batch_size` recordings together, with as many again under way
to keep the batches full, and yields their results in order. Its input may be a generator; files are read ahead
on threads.

```python
d = Diarizer.from_pretrained("nvidia/Nemotron-3-Diarization", batch_size=4)
for path, r in zip(paths, d.diarize_batch(paths)):
    ...
```

**Streaming settings**: the defaults are chunk 340, right context 40, FIFO 40, speaker cache 264 and update
period 300 (encoder frames of 80 ms), with threshold 0.5. Pass a `StreamingConfig` to change them.
Longer chunks are faster but less accurate: chunk 680 runs 1.2 times as fast (fp16, batch 16), and DER rises from
5.8% to 7.5% on VoxConverse test and from 24.4% to 26.0% on the 2-5 h AMI concatenations.

**Speaker continuity.** By default, once the compressed cache represents all eight channels, clear
single-speaker frames leaving the FIFO get an additional half bit of weight in the selection score.
For each such channel, its best older examples (up to 16 by default) also receive a bonus so that a
long turn is less likely to erase past evidence. Neither adjustment changes past output, chunk size,
lookahead, cache size or the engine. A channel can still change speakers.

Use `StreamingConfig(refresh_cache=False)` or `--no-refresh-cache` for the original NeMo selection
rule with exact frame times. `nemo_compat=True` and `--nemo-compat` select that rule and NeMo's time
formatting together. See the long-recording caveat below.

**Inputs over 600 s**: features are computed in 600 s pieces with enough context that the result equals the
whole-signal features. NeMo computes them in one call; for 12 h of audio, its complex STFT alone is ~9 GB.

## Speed against compiled NeMo

NeMo's fast path is `compile_encoder=true` in its
[evaluation script](https://github.com/NVIDIA-NeMo/Speech/blob/main/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py):
bf16 and `torch.compile` of the encoder. [NVIDIA-NeMo/Speech#16276](https://github.com/NVIDIA-NeMo/Speech/pull/16276)
(open, at `54331e37`) adds CUDA graphs. RTFx on one H200, same recordings and streaming settings, warm, one pass
over the list:

| | NeMo, compiled | NeMo, compiled + graphs | this package, fp16 | vs the fastest NeMo |
|---|---|---|---|---|
| 32 × 900 s, one at a time | 5,727 | 6,588 | 13,282 | 2.0× |
| 32 × 900 s, batches | 31,859 | 27,376 | 40,076 | 1.26× |
| 50 recordings of 1-16 min, one at a time | 5,701 | 6,393 | 12,304 | 1.9× |
| 50 recordings of 1-16 min, batches | 19,685 | 18,062 | 36,656 | 1.9× |

* Batched rows give each system's best measured size: 16 for this package, 32 for compiled NeMo on equal lengths
  and 16 otherwise. On unequal lengths NeMo runs with `async_streaming`.
* NeMo's cells are its better result with audio in pinned or in pageable memory. Its script uses pageable memory,
  which gives 25,015-27,648 and 16,152 in the compiled batch rows.
* NeMo's time covers upload, features, the streaming loop and the copy of the probabilities to the host. This
  package's time also includes the turns (2% of it).
* Without compilation, NeMo in bf16 reaches 1,304 one at a time and 15,340 at batch 32 on the 900 s recordings.
* Compiled NeMo's decisions differ from fp32 NeMo's in 0.4-1.4% of the frames.
* NeMo was `cf724ac3` with torch 2.14, run by `tools/bench_nemo.py`. The PR's tree predates the checkpoint's
  auxiliary training head, so the script skips those weights, which inference does not use.

## Speed and agreement with NeMo in fp32

These comparisons are about identical output. NeMo here is eager fp32, one recording at a time, which is not its
fast path: for speed, use the table above.

The comparisons below use the original scoring rule (`refresh_cache=False`) unless they say otherwise.
All measurements were made on one H200, with NeMo and this package in the same job. NeMo is
`SortformerEncLabelModel.diarize()` from [NeMo Speech](https://github.com/NVIDIA-NeMo/Speech) `cf724ac3` (fp32),
with the same streaming settings and the same 600 s feature pieces.
* **Speed**: 22.9 h of audio: 50 VoxConverse dev recordings (1–16 min) and six concatenations of AMI test
  meetings (2–5 h; see Accuracy).
* **RTFx** is audio seconds / wall seconds, warm, one recording at a time. It includes features, the copy to the
  host and the turns.
* **Load time**: once the engine is in the cache, or including the first-use build.
* **Identical turns**: recordings whose turn strings equal NeMo's, over AMI, CSJ and VoxConverse (504 recordings).
  Measured with `nemo_compat=True`. The default output has exact times, so its strings differ from NeMo's
  float32-rounded ones by up to 1 ms, and it keeps turns past 5 h 58 m.
* **DER vs NeMo**: the DER of the turns with NeMo's turns as the reference, per evaluation set.

| | RTFx | vs NeMo | load | identical turns | DER vs NeMo |
|---|---|---|---|---|---|
| NeMo | 990 | 1× | 15 s (+ imports) | – | – |
| **TensorRT fp32 (default)** | **3,165** | **3.2×** | 1.1 s / 37 s with build | 479 / 504 | ≤ 0.18% |
| TensorRT fp16 | 10,174 | 10.3× | 0.9 s / 99 s with build | 29 / 504 | 0.4–2.6% |
| PyTorch fp32 (`backend="torch"`) | 2,702 | 2.7× | 0.2 s | 474 / 504 | ≤ 0.38% |

The fp16 row was measured with TensorRT's own attention; the next section has the current fp16 engine.

### Batches, TF32 and the wgmma attention kernel

Measured on one H200 on the 50 VoxConverse recordings of the table above (4.8 h; four passes over the list for
the batched rows), so these numbers compare with each other, not with that table. Agreement is over all 504
recordings and, for frames, also the six AMI concatenations.

| | RTFx | identical turns | frames whose decision differs from NeMo's |
|---|---|---|---|
| fp32, one at a time (default) | 3,117 | 479 / 504 | 0.10% |
| **fp32, batch 4** | **4,377** | **479 / 504** | **0.10%** |
| tf32, one at a time | 8,611 | 88 / 504 | 2.5% |
| tf32, batch 16 | 16,766 | 78 / 504 | 2.9% |
| fp16, one at a time | 11,383 | 28 / 504 | 2.2% |
| fp16, batch 16 | 30,512 | 24 / 504 | 2.9% |

* These rows are from before two later speedups, and with the original cache. The current code with the default
  cache refresh, which costs no measurable speed: fp32 3,074 (batch 4: 4,537), fp16 11,664, **fp16 at batch 16
  37,694** (16 passes over the list; 33,223 before the two; 39,246 since the turns are made faster):
  * Full batches: twice as many recordings as the batch size are under way, so steps stay full while recordings
    end and others start (91% → 99% of the rows in use).
  * The fp16 engine evaluates GELU as a polynomial in fp16 instead of through erf, which takes 8% off a step.
    Against torch fp32, the engine's mean error stays at 2.4e-5 (2.2e-5 before).
* **fp16**: batch 16 is the useful size. Batches of 32 and 64 are no faster.
* **fp32**: batch 4 is the useful size. Batch 16 is no faster (IEEE fp32 products do not run on the tensor
  cores), and its kernels round differently: 482 / 504 recordings are identical, but 3.0% of the frames of the
  2-5 h concatenations change (0.03% at batch 1 and 4).
* **tf32** agrees with NeMo no better than fp16 does, and is slower.
* **Attention**: on Hopper GPUs the fp16 and tf32 engines use a kernel of this package
  (`attn_plugin.py`, warpgroup MMAs, compiled into the engine) in place of TensorRT's: 7.7 instead of 16.6 µs
  per layer in the fp16 engine, 10,222 → 11,264 RTFx one at a time (tf32: 6,496 → 8,257). The hardware has no
  IEEE fp32 form of these instructions, so the fp32 engine cannot use it. Building needs PyTorch's Triton with
  Gluon (tested: Triton 3.8, torch 2.14); without it TensorRT's attention is used, and a warning says so.

**Where the speed comes from**: a step covers 27.2 s of audio.
* NeMo spends ~27 ms on it, ~26 ms of that in the encoder (fp32 FlexAttention and GEMMs).
* Averaged over the benchmark, including per-recording work, the fp32 engine takes ~8.6 ms per step and fp16
  ~2.7 ms. Each steady step is a single CUDA-graph replay that also holds the FIFO / speaker-cache update and the
  compression.
* Model load drops from NeMo's 15 s (plus its imports) to about 1 s.
* The command line on a 17.5 min meeting takes 46 s from process start to exit on an empty cache, including the
  engine build, and 3 s once the engine is cached.

**Bitwise check**: with NeMo's own attention kernel (`attention="flex"`, eager, slow), this implementation
reproduces NeMo bit for bit on the 16 AMI test meetings (9 h) and two clips:
* the probabilities and turn strings
* every speaker-cache selection

Everything else differs only by kernel rounding, which the cache compression can amplify (see Precision).

### Accuracy (DER %, collar 0.25 s / 0 s, overlap scored, pyannote.metrics)

| set | NeMo | TensorRT fp32 | TensorRT fp16 | fp16, batch 16 |
|---|---|---|---|---|
| AMI test, Mix-Headset, only_words references (16 meetings) | 24.37 / 25.96 | 24.37 / 25.96 | 24.37 / 25.95 | 24.37 / 25.96 |
| AMI test meetings concatenated (6 recordings, 2–5 h, 4 or 8 speakers) | 24.39 / 26.04 | 24.39 / 26.04 | 24.42 / 26.06 | 24.38 / 26.02 |
| CSJ dialogues (40, Japanese) | 8.39 / 12.99 | 8.39 / 12.99 | 8.38 / 12.97 | 8.36 / 12.96 |
| VoxConverse test (232) | 6.43 / 8.38 | 6.45 / 8.40 | 6.42 / 8.38 | 6.44 / 8.39 |
| VoxConverse dev (216) | 4.17 / 5.78 | 4.17 / 5.78 | 4.15 / 5.75 | 4.32 / 5.92 |

That table is from before the fp16 engine's GELU polynomial. With the current engines and the default cache
refresh, on the same sets:

| set | TensorRT fp32, alone and batch 4 | TensorRT fp16 | fp16, batch 16 |
|---|---|---|---|
| AMI test | 24.37 / 25.96 | 24.36 / 25.94 | 24.37 / 25.96 |
| AMI test meetings concatenated | 24.33 / 25.97 | 24.37 / 26.01 | 24.36 / 26.00 |
| CSJ dialogues | 8.39 / 12.99 | 8.40 / 13.00 | 8.37 / 12.97 |
| VoxConverse test | 5.77 / 7.75 | 6.03 / 8.00 | 5.77 / 7.75 |
| VoxConverse dev | 4.00 / 5.61 | 3.95 / 5.56 | 3.81 / 5.43 |

* **AMI concatenations**: the four meetings of each test series (same 4 participants) in one recording, and two
  series per recording (8 speakers). They test long-form behaviour with real labels.
* **VoxConverse**: up to 21 speakers against the model's 8. The numbers compare implementations, not the
  model's published results.

### Precision

**Why outputs diverge**: every step's speaker cache is chosen by hard decisions (p > 0.5, score > 0, top-k).
* A rounding difference near such a boundary changes which frames are kept.
* From then on, the run continues from a different cache.

**fp32 (default)**, with the original cache: rounding differences are ~1e-5, so this rarely happens.
* All 16 AMI meetings and 39 of 40 CSJ dialogues give NeMo's turns exactly.
* On the 2–5 h AMI concatenations, 0.03% of frames change.
* It can still happen on hard input. On all 16 AMI test meetings in one 9 h recording (16 speakers, twice the
  model's capacity), fp32 follows NeMo to within 4e-4 for 3.2 h. Then one cache decision flips, and 9.5% of the
  frames differ from there on. The PyTorch path flips at the same step.

**fp16**: rounding differences are ~1e-2.
* With the original cache, 0.3% of frames change on AMI and CSJ, 2–3% on VoxConverse, and 3.5% on the AMI
  concatenations (batch 16: 6.7%). DER vs NeMo on the concatenations is 1.2% (batch 16: 1.3%).
* Against the human labels it is as accurate (within 0.03 pt of NeMo on every set; within 0.15 pt in batches of
  16), but it is not NeMo's output.

**The head's conv**: the encoder runs in TensorRT. With fp32, the head runs in PyTorch, because NeMo's
subpixel conv runs in TF32 (cuDNN's default) and a full-fp32 conv in the engine would differ by 3e-4.

## NeMo drops turns past 5 h 58 m

NeMo's `diarize()` text output (`speaker_utils.generate_diarization_output_lines` → `merge_float_intervals` →
`fl2int`) converts seconds × 10⁵ to int32 through a float32 tensor. That has two effects:
* Times past 2³¹ / 10⁵ s = 21,474.84 s overflow and later turns fail `stt < end`.
  A turn straddling this limit is either lost or truncated, depending on the CPU's float-to-int
  conversion. Reported upstream as [NVIDIA-NeMo/Speech#16448](https://github.com/NVIDIA-NeMo/Speech/issues/16448).
* Earlier times drift by up to ~1 ms. Past 2²⁴ / 10⁵ ≈ 168 s they are float32-quantized, e.g. 16384.03 →
  `16384.029`.

This issue affects only time conversion. On the 16 AMI test meetings concatenated into one 9.06 h recording, NeMo returns
11,432 turns, the last ending at 21,474.4 s. NeMo's own probabilities converted here give 22,098 turns, up to the
end of the recording at 32,617.5 s; 10,666 of them end after 5 h 58 m. By default this package computes exact
times (frame index × 10 ms) and keeps every turn. `nemo_compat=True` reproduces NeMo's
strings exactly, drop included, which is what the agreement numbers above use.

## How it works

The streaming loop follows NeMo's synchronous `forward_streaming` (see [docs/streaming.md](docs/streaming.md)):
1. The step's 27.2 s chunk (+3.2 s right context) is stacked and projected.
2. It is appended to `[speaker cache (264) | FIFO (40)]`.
3. The 684-frame sequence is re-encoded by the 31-layer Transformer (RoPE).
4. The 8× subpixel head gives 10 ms probabilities.
5. Popped FIFO frames go to the cache, which is compressed back to 264 frames.

The main differences from NeMo's loop are listed below.
* **Cache refresh** favors both new, clear speech and the strongest past examples of the active
  channels once all channels are represented. Disabling refresh restores the original ranking.
* **Fixed shapes**: all steps but the first have the same shapes. The first and steady steps are captured as
  CUDA graphs. A recording's last one or two steps are the steady step with zero-padded features and a key mask,
  so steps of different recordings, at any position, run in one batch (`batch.py`).
* **GELU**: the fp16 engine uses a polynomial (`modeling.fast_gelu`), the others the exact function.
* **Precision split**: only the encoder (and for fp16 the head) is in TensorRT. Pre-encode, the cache update and
  the compression stay fp32 PyTorch.
* **No growing buffers**: outputs go into one preallocated buffer instead of NeMo's growing `torch.cat`.

Engines are cached under `$NEMOTRON_DIAR_TRT_CACHE` (default `~/.cache/nemotron_diar_trt`), keyed by:
* GPU
* TensorRT version
* options
* `EXPORT_VERSION`

## License

Apache-2.0. The streaming algorithm and the cache compression follow NVIDIA NeMo (Apache-2.0). The model
weights are NVIDIA's and come with their own license (see the model card).

## Development

Layout:
* `src/nemotron_diar_trt/`
  * `modeling.py`: frontend, encoder, head
  * `streaming.py`: loop, cache update, compression
  * `batch.py`: padded steps of several recordings as CUDA graphs (TensorRT)
  * `runtime.py`: CUDA graphs at exact lengths (torch backend)
  * `attn_plugin.py`: the wgmma attention kernel
  * `trt.py`: export, build, run
  * `postprocess.py`: turns
* `tools/`: evaluation against NeMo. The NeMo reference runs in its own environment (`tools/nemo_env`, NeMo
  Speech `cf724ac3`, torch 2.14.0) and is never a dependency of the package.
* `scripts/`: PBS job helpers. Environments are packed as tarballs and unpacked on the node's local disk; local
  paths go in `.cache/job.env`.

```bash
uv run pytest                                      # CPU tests (tiny random models); the GPU tests run in jobs
scripts/build_env_tar.sh main                      # torch + TensorRT env -> .cache/envs/nemotron-env.tar.zst
scripts/build_env_tar.sh ref                       # NeMo reference env   -> .cache/envs/nemo-ref.tar.zst
NEMOTRON_DIAR_DATA=data python -I tools/prepare_data.py --out .cache    # evaluation lists and references
scripts/qsub_pool.sh "CMD=tools/eval.sh~@,REF_ENV=1"     # NeMo, agreement and speed, as one GPU job
UV_PROJECT_ENVIRONMENT=/tmp/der-env uv run --project tools/der python tools/der.py \
  --lists .cache/lists/ami.jsonl --hyp nemo=outputs/job-X/nemo --hyp trt=outputs/job-X/parity/trt-float32 --vs nemo
```

**Evaluation data** (downloaded or local, not in the repository):
* [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) Mix-Headset test meetings, with
  [BUTSpeechFIT/AMI-diarization-setup](https://github.com/BUTSpeechFIT/AMI-diarization-setup) references.
* [VoxConverse](https://github.com/joonson/voxconverse) dev / test.
* [CSJ](https://clrd.ninjal.ac.jp/csj/en/) dialogues (licensed; optional).
