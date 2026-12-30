"""Names of the variants tools/bench.py and tools/parity.py run.

trt-<float32|tf32|float16>[+b<N>][+torchhead|+enginehead][+trtattn|+wgmma][+refresh], torch[+b<N>] (CUDA
graphs) or torch-eager. +refresh only matters to tools/parity.py, which otherwise uses NeMo's cache rule.
"""

from nemotron_diar_trt.api import Diarizer


def make(variant, model, **kw):
    name, *flags = variant.split("+")
    batch = next((int(f[1:]) for f in flags if f[0] == "b" and f[1:].isdigit()), 1)
    if name.startswith("trt-"):
        head = {"torchhead": False, "enginehead": True}
        attention = {"trtattn": "trt", "wgmma": "wgmma"}
        return Diarizer.from_pretrained(model, backend="trt", dtype=name[4:], batch_size=batch,
                                        engine_head=next((head[f] for f in flags if f in head), None),
                                        engine_attention=next((attention[f] for f in flags if f in attention), None),
                                        **kw)
    return Diarizer.from_pretrained(model, backend="torch", graphs=name != "torch-eager", batch_size=batch, **kw)
