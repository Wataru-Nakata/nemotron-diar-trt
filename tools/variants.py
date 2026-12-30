"""Names of the variants tools/bench.py and tools/parity.py run.

trt-<float32|tf32|float16>[+b<N>][+torchhead|+enginehead][+trtattn|+wgmma][+refresh], torch[+b<N>] (CUDA
graphs) or torch-eager. +c<N>: chunk length; +s<N>: recordings under way (default: twice the batch). +refresh only matters to tools/parity.py, which otherwise uses NeMo's cache rule.
"""

from nemotron_diar_trt.api import Diarizer
from nemotron_diar_trt.batch import BatchStreamer
from nemotron_diar_trt.config import StreamingConfig


def make(variant, model, **kw):
    name, *flags = variant.split("+")
    number = {f[0]: int(f[1:]) for f in flags if f[1:].isdigit()}
    batch = number.get("b", 1)
    if "c" in number:
        kw["streaming"] = StreamingConfig(chunk_len=number["c"])
    if name.startswith("trt-"):
        head = {"torchhead": False, "enginehead": True}
        attention = {"trtattn": "trt", "wgmma": "wgmma"}
        d = Diarizer.from_pretrained(model, backend="trt", dtype=name[4:], batch_size=batch,
                                        engine_head=next((head[f] for f in flags if f in head), None),
                                        engine_attention=next((attention[f] for f in flags if f in attention), None),
                                        **kw)
        if "s" in number:
            old = d.streamer
            d.streamer = BatchStreamer(old.model, old.sc, old.encode, old.pad_to, old.batch, slots=number["s"])
        return d
    return Diarizer.from_pretrained(model, backend="torch", graphs=name != "torch-eager", batch_size=batch, **kw)
