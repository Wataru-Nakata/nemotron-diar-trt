"""nemotron-diar-trt diarize <audio>... : print NeMo-style turn lines per file."""

from __future__ import annotations

import argparse
import os


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nemotron-diar-trt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("diarize", help="print 'start end speaker_k' lines for 16 kHz audio files")
    d.add_argument("audio", nargs="+")
    d.add_argument("--model", default=os.environ.get("NEMOTRON_DIAR_MODEL", "nvidia/Nemotron-3-Diarization"),
                   help=".nemo file, its directory or Hugging Face repo (default: $NEMOTRON_DIAR_MODEL or the repo)")
    d.add_argument("--backend", default="trt", choices=["trt", "torch"])
    d.add_argument("--dtype", default="float32", choices=["float32", "tf32", "float16", "bfloat16"],
                   help="TensorRT precision (tf32 and float16 are faster and can affect speaker assignments)")
    d.add_argument("--nemo-compat", action="store_true", help="use NeMo's original cache and turn formatting")
    d.add_argument("--no-refresh-cache", dest="refresh_cache", action="store_false",
                   help="use the original NeMo cache while keeping exact frame times")
    d.add_argument("--batch-size", type=int, default=1, help="files to run together")
    args = ap.parse_args(argv)

    from .api import Diarizer
    from .config import StreamingConfig

    diarizer = Diarizer.from_pretrained(args.model, backend=args.backend, dtype=args.dtype,
                                        streaming=StreamingConfig(refresh_cache=args.refresh_cache),
                                        nemo_compat=args.nemo_compat, batch_size=args.batch_size)
    for path, result in zip(args.audio, diarizer.diarize_batch(args.audio)):
        for line in result.lines:
            print(f"{path}\t{line}")


if __name__ == "__main__":
    main()
