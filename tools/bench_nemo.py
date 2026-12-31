"""Speed of NeMo's streaming Sortformer as NeMo's own evaluation script runs it: eager, compiled, or CUDA graphs.

The settings are those of examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py: the model cast to
bf16 under autocast, `compile_encoder` = torch.compile(encoder, dynamic=True), batches sorted by length. --mode graphs
is the streaming CUDA graph mode of NVIDIA-NeMo/Speech#16276 and needs that tree on PYTHONPATH with --pr-script.
Timed: upload, features, streaming loop and the probabilities on the CPU (no turns), after warm-up passes, so without
compilation. Streaming settings and audio are tools/bench.py's.

    python tools/bench_nemo.py --lists .cache/lists/ami900.jsonl --mode compiled --precision bf16 --batch 32
"""

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemo_ref import default_model, load_items, read_audio, sync  # noqa: E402

from nemotron_diar_trt.config import StreamingConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", nargs="+", required=True)
    ap.add_argument("--mode", choices=["eager", "compiled", "graphs"], default="compiled")
    ap.add_argument("--graph-backend", choices=["inductor", "cudagraphs"], default="inductor")
    ap.add_argument("--precision", choices=["32", "bf16"], default="bf16")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--async-streaming", action="store_true", help="per-row state updates, for unequal lengths")
    ap.add_argument("--pr-script", type=Path)
    ap.add_argument("--warmup", type=int, default=2, help="passes over the list before the timed ones")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--pin", action="store_true", help="upload from pinned memory, which the script does not")
    ap.add_argument("--trace", type=Path, help="write a torch.profiler trace of one more pass")
    ap.add_argument("--save", type=Path, help="write the decisions (p > 0.5) per recording to this .npz")
    ap.add_argument("--model", default=default_model())
    args = ap.parse_args()
    from nemo.collections.asr.models import SortformerEncLabelModel

    from nemotron_diar_trt.checkpoint import resolve_nemo

    torch.backends.cudnn.deterministic = True  # as the script
    from nemo.collections.asr.losses import bce_loss

    if not hasattr(bce_loss, "BCEWithLogitsLoss"):  # the PR's tree lacks the training loss the checkpoint names

        class BCEWithLogitsLoss(bce_loss.BCELoss):
            def __init__(self, *args, **kwargs):
                super().__init__()

        BCEWithLogitsLoss.__module__ = bce_loss.__name__
        bce_loss.BCEWithLogitsLoss = BCEWithLogitsLoss
        load = SortformerEncLabelModel.load_state_dict  # nor has it the head of that loss, unused in inference

        def load_without_activity_head(self, state, *args, **kwargs):
            state = {k: v for k, v in state.items() if not k.startswith("sortformer_modules.activity_head.")}
            return load(self, state, *args, **kwargs)

        SortformerEncLabelModel.load_state_dict = load_without_activity_head
    torch.set_float32_matmul_precision("highest")
    model = SortformerEncLabelModel.restore_from(str(resolve_nemo(args.model)), map_location="cuda").eval()
    if args.precision == "bf16":
        model = model.to(dtype=torch.bfloat16).eval()
    sc = StreamingConfig()
    for name in ("chunk_len", "chunk_left_context", "chunk_right_context", "fifo_len", "spkcache_len",
                 "spkcache_update_period"):
        setattr(model.sortformer_modules, name, getattr(sc, name))
    model.async_streaming, model.async_pad_to_max = args.async_streaming, args.mode == "graphs"
    model._check_streaming_parameters()
    if args.mode == "compiled":
        model.encoder = torch.compile(model.encoder, dynamic=True)
    elif args.mode == "graphs":
        spec = importlib.util.spec_from_file_location("nemo_e2e", args.pr_script)
        script = importlib.util.module_from_spec(spec)
        sys.modules["nemo_e2e"] = script
        spec.loader.exec_module(script)
        cfg = script.DiarizationConfig(streaming_mode=True, async_pad_to_max=True, compile_cuda_graphs=True,
                                       compile_backend=args.graph_backend)
        script.resolve_cuda_graph_config(cfg, "cuda")
        model.encoder = torch.compile(model.encoder, **script.resolve_encoder_compile_kwargs(cfg))
        script.install_cuda_graph_boundary(script.resolve_cuda_graph_mode(cfg), model)
    items = load_items(args.lists)
    audios = [read_audio(i) for i in items]
    order = sorted(range(len(items)), key=lambda i: -len(audios[i]))
    batches = []
    for k in range(0, len(order), args.batch):
        rows = order[k : k + args.batch]
        padded = torch.zeros(len(rows), len(audios[rows[0]]))
        for r, i in enumerate(rows):
            padded[r, : len(audios[i])] = torch.from_numpy(np.asarray(audios[i], np.float32))
        batches.append((rows, padded.pin_memory() if args.pin else padded, torch.tensor([len(audios[i]) for i in rows])))

    def run():
        out = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=model.dtype, enabled=args.precision == "bf16"):
            for rows, audio, lengths in batches:
                preds = model.forward(audio_signal=audio.cuda(), audio_signal_length=lengths.cuda()).cpu()
                out.update({i: p for i, p in zip(rows, preds)})
        return out

    t0 = time.perf_counter()
    for _ in range(args.warmup):
        run()
    sync()
    warmup = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()
    walls = []
    for _ in range(args.passes):
        sync()
        t0 = time.perf_counter()
        out = run()
        sync()
        walls.append(time.perf_counter() - t0)
    if args.trace:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            run()
            sync()
        prof.export_chrome_trace(str(args.trace))
    if args.save:
        np.savez_compressed(args.save, **{items[i]["id"]: np.packbits((p.float().numpy() > 0.5)[: len(audios[i]) // 160])
                                          for i, p in out.items()})
    seconds = sum(len(a) for a in audios) / 16000
    print(json.dumps({"mode": args.mode + (f"/{args.graph_backend}" if args.mode == "graphs" else ""),
                      "precision": args.precision, "batch": args.batch, "async": args.async_streaming, "pinned": args.pin,
                      "list": Path(args.lists[0]).stem, "hours": round(seconds / 3600, 2),
                      "rtfx": round(seconds / sorted(walls)[len(walls) // 2]), "walls": [round(w, 3) for w in walls],
                      "warmup_seconds": round(warmup, 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
                      "torch": torch.__version__}), flush=True)


if __name__ == "__main__":
    main()
