"""The encoder's self-attention as a TensorRT plugin: a Hopper kernel on warpgroup MMAs (wgmma), in Gluon.

TensorRT 11.4 runs this encoder's fp16 attention with a fused kernel on the older per-warp MMAs
(`_gemm_mha_v2`). `attn` replaces it (RoPE and the transposes stay with TensorRT, which fuses them into one
cheap kernel):

    q, k, v [B, H, T, D], lengths [B] -> [B, T, H D]     (keys >= lengths masked)

* One program per (row, head, block of BM queries) walks the keys in blocks of BN with a running softmax in
  base 2 (one `ex2` per score). The probabilities stay in registers as the A operand of the second product.
* fp16: keys and values go straight from L2 to shared memory (cp.async) into two buffers, the next block while
  the MMAs and the softmax of this one run. What costs time here is the per-element work on registers, not the
  MMAs: a first version that rotated the keys (RoPE) inside this kernel spent about as much on them as on the
  softmax.
* TF32: that form of the instruction has no transpose flags: B must be contiguous along the summed dimension. The
  keys are; the values pass through registers and are stored transposed.

wgmma multiplies fp16, bf16 or TF32 (fp32 rounded to 10 mantissa bits) and accumulates in fp32; there is no
IEEE fp32 form, so the plugin serves the "float16" and "tf32" engines only. It is ahead-of-time: the engine
holds the kernel's PTX, so running it needs neither Triton nor this registration.
"""

# no `from __future__ import annotations`: TensorRT reads the plugin functions' annotations as types
import functools
import logging
import math
import traceback
from typing import List, Tuple, Union

import torch

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import constexpr_function
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.ampere import async_copy
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
except ImportError:  # no Triton, or one without Gluon: engines are built with TensorRT's own attention
    gluon = None

log = logging.getLogger("nemotron_diar_trt")

NAMESPACE = "nemotron_diar_trt"
HEAD_DIM = 64
# (BM queries, BN keys per step, warps, queries in registers instead of shared memory). TensorRT times them all
# and keeps the fastest. At most 48 KB of shared memory: its ahead-of-time launch does not opt into more.
TACTICS = {
    "fp16": [(64, 64, 4, True), (64, 64, 4, False), (128, 64, 8, True)],
    "fp32": [(64, 64, 4, True), (64, 32, 4, True), (128, 32, 8, True), (128, 64, 8, True)],
}  # fmt: skip
MAX_SHARED = 48 * 1024
_HEADS = 0  # of the model being built (register)
_REGISTERED = False


@functools.cache
def unavailable() -> str | None:
    """Why the plugin cannot be built here (None: it can)."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    if torch.cuda.get_device_capability()[0] != 9:
        return "wgmma needs a Hopper GPU (sm_90)"
    if gluon is None:
        return "Triton with Gluon is not installed (it comes with PyTorch 2.14)"
    try:
        import tensorrt.plugin as trtp
    except ImportError as e:
        return f"TensorRT's Python plugin API does not import ({e})"
    return None if hasattr(trtp, "aot_impl") else "TensorRT has no ahead-of-time Python plugins (>= 10.16)"


# --- the op in PyTorch, standing for the plugin in the exported graph ---


@torch.library.custom_op("nemotron_diar_trt::attn", mutates_args=())
def attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Reference implementation, in fp32."""
    b, h, t, d = q.shape
    ok = torch.arange(t, device=q.device)[None, :] < lengths[:, None]
    scores = q.float() @ k.float().transpose(-2, -1) * d**-0.5
    p = scores.masked_fill(~ok[:, None, None, :], float("-inf")).softmax(-1)
    return (p @ v.float()).transpose(1, 2).reshape(b, t, h * d).to(q.dtype)


@attn.register_fake
def _(q, k, v, lengths):
    b, h, t, d = q.shape
    return q.new_empty(b, t, h * d)


def onnx_translations() -> dict:
    """`custom_translation_table` entries for `torch.onnx.export`."""
    import onnxscript
    from onnx.defs import OpSchema

    schema = OpSchema(
        "attn", NAMESPACE, 1,
        inputs=[*(OpSchema.FormalParameter(n, "T") for n in "qkv"), OpSchema.FormalParameter("lengths", "L")],
        outputs=[OpSchema.FormalParameter("output", "T")],
        type_constraints=[("T", ["tensor(float16)", "tensor(float)"], ""), ("L", ["tensor(int32)"], "")],
        attributes=[OpSchema.Attribute(a, OpSchema.AttrType.STRING, "") for a in ("plugin_namespace",
                                                                                 "plugin_version")])
    op = onnxscript.values.Op(onnxscript.values.Opset(NAMESPACE, 1), "attn", schema)

    def translate(*args):
        return op(*args, plugin_namespace=NAMESPACE, plugin_version="1")

    return {torch.ops.nemotron_diar_trt.attn.default: translate}


# --- the kernel ---

if gluon is not None:

    @constexpr_function
    def _mma_layout(bm, n, bits, warps):
        """Accumulator layout of a [bm, n] wgmma result: 16 rows per warp, the columns split over what is left."""
        return gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[warps, 1],
                                         instr_shape=[16, n // max(1, warps * 16 // bm), 256 // bits])

    @constexpr_function
    def _smem(rows, cols, bits):
        return gl.NVMMASharedLayout.get_default_for([rows, cols], gl.float16 if bits == 16 else gl.float32)

    @constexpr_function
    def _elt(bits):
        return gl.float16 if bits == 16 else gl.float32

    @constexpr_function
    def _precision(bits):
        return "ieee" if bits == 16 else "tf32"

    @constexpr_function
    def _rows(cols, bits, warps):
        """[rows, cols] with 16 contiguous bytes per thread (what one cp.async copies)."""
        n = 128 // bits
        return gl.BlockedLayout([1, n], [32 * n // cols, cols // n], [warps, 1], [1, 0])

    @gluon.jit
    def _attn_kernel(q, k, v, lengths, T, y, H: gl.constexpr, D: gl.constexpr, BM: gl.constexpr,
                     BN: gl.constexpr, NW: gl.constexpr, BITS: gl.constexpr, QREG: gl.constexpr,
                     SCALE: gl.constexpr):  # fmt: skip
        ELT: gl.constexpr = _elt(BITS)
        PREC: gl.constexpr = _precision(BITS)
        rl: gl.constexpr = _rows(D, BITS, NW)
        cl: gl.constexpr = gl.BlockedLayout([4, 1], [16, 2], [1, NW], [0, 1])  # [D, keys] (TF32)
        ls: gl.constexpr = _mma_layout(BM, BN, BITS, NW)  # scores
        lo: gl.constexpr = _mma_layout(BM, D, BITS, NW)  # output
        aq: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=ls, k_width=32 // BITS)
        ap: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=lo, k_width=32 // BITS)

        bh = gl.program_id(0)
        b = bh // H
        h = bh - b * H
        head = bh.to(gl.int64) * T * D
        n = gl.minimum(gl.load(lengths + b), T)
        q0 = gl.program_id(1) * BM
        rq = q0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl))
        rk = gl.arange(0, BN, layout=gl.SliceLayout(1, rl))
        d = gl.arange(0, D, layout=gl.SliceLayout(0, rl))
        dk = gl.arange(0, D, layout=gl.SliceLayout(1, cl))
        ck = gl.arange(0, BN, layout=gl.SliceLayout(0, cl))
        js = gl.arange(0, BN, layout=gl.SliceLayout(0, ls))

        qr = gl.load(q + head + rq[:, None] * D + d[None, :], mask=(rq < T)[:, None] & (d >= 0)[None, :], other=0.0)
        if QREG:
            qa = gl.convert_layout(qr, aq)
        else:
            qa = gl.allocate_shared_memory(ELT, [BM, D], _smem(BM, D, BITS))
            qa.store(qr)
        ks = gl.allocate_shared_memory(ELT, [2, BN, D], _smem(BN, D, BITS))
        async_copy.async_load(ks.index(0), k + head + rk[:, None] * D + d[None, :],
                              mask=(rk < n)[:, None] & (d >= 0)[None, :])
        if BITS == 16:
            vs = gl.allocate_shared_memory(ELT, [2, BN, D], _smem(BN, D, BITS))
            async_copy.async_load(vs.index(0), v + head + rk[:, None] * D + d[None, :],
                                  mask=(rk < n)[:, None] & (d >= 0)[None, :])
            vr = 0
        else:
            vs = gl.allocate_shared_memory(ELT, [D, BN], _smem(D, BN, BITS))
            vr = gl.load(v + head + ck[None, :] * D + dk[:, None], mask=(ck < n)[None, :] & (dk >= 0)[:, None],
                         other=0.0)
        async_copy.commit_group()

        m_i = gl.full([BM], float("-inf"), gl.float32, layout=gl.SliceLayout(1, ls))
        l_i = gl.zeros([BM], gl.float32, layout=gl.SliceLayout(1, ls))
        acc = gl.zeros([BM, D], gl.float32, layout=lo)
        at = 0  # which of the two buffers holds this block
        for j0 in range(0, n, BN):
            j1 = j0 + BN
            nxt = 1 - at
            async_copy.async_load(ks.index(nxt), k + head + (j1 + rk)[:, None] * D + d[None, :],
                                  mask=((j1 + rk) < n)[:, None] & (d >= 0)[None, :])
            if BITS == 16:
                async_copy.async_load(vs.index(nxt), v + head + (j1 + rk)[:, None] * D + d[None, :],
                                      mask=((j1 + rk) < n)[:, None] & (d >= 0)[None, :])
            else:
                vs.store(vr)
                vr = gl.load(v + head + (j1 + ck)[None, :] * D + dk[:, None],
                             mask=((j1 + ck) < n)[None, :] & (dk >= 0)[:, None], other=0.0)
            async_copy.commit_group()
            async_copy.wait_group(1)
            fence_async_shared()
            gl.barrier()
            sc = gl.zeros([BM, BN], gl.float32, layout=ls)
            sc = warpgroup_mma(qa, ks.index(at).permute((1, 0)), sc, precision=PREC, is_async=True)
            sc = warpgroup_mma_wait(0, deps=[sc])
            sc = gl.where(((j0 + js) < n)[None, :], sc, float("-inf"))
            m_new = gl.maximum(m_i, gl.max(sc, axis=1) * SCALE)
            p = gl.exp2(sc * SCALE - m_new[:, None])
            alpha = gl.exp2(m_i - m_new)
            l_i = l_i * alpha + gl.sum(p, axis=1)
            acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, lo))[:, None]
            pa = gl.convert_layout(p.to(ELT), ap)
            if BITS == 16:
                acc = warpgroup_mma(pa, vs.index(at), acc, precision=PREC, is_async=True)
            else:
                acc = warpgroup_mma(pa, vs.permute((1, 0)), acc, precision=PREC, is_async=True)
            acc = warpgroup_mma_wait(0, deps=[acc])
            m_i = m_new
            at = nxt
            gl.barrier()
        async_copy.wait_group(0)
        out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, lo))[:, None]
        out = gl.convert_layout(out.to(ELT), rl)
        dst = y + (b.to(gl.int64) * T + rq)[:, None] * (H * D) + h * D + d[None, :]
        gl.store(dst, out, mask=(rq < T)[:, None] & (d >= 0)[None, :])


def _consts(heads: int, dtype: str, config: tuple) -> dict:
    bm, bn, warps, qreg = config
    return dict(H=heads, D=HEAD_DIM, BM=bm, BN=bn, NW=warps, BITS=16 if dtype == "fp16" else 32, QREG=qreg,
                SCALE=HEAD_DIM**-0.5 * math.log2(math.e))


def run(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, lengths: torch.Tensor, config: tuple | None = None,
        out: torch.Tensor | None = None) -> torch.Tensor:
    """The kernel on torch tensors (benchmarks and tests)."""
    b, h, t, d = q.shape
    dtype = "fp16" if q.dtype == torch.float16 else "fp32"
    config = config or TACTICS[dtype][0]
    y = torch.empty(b, t, h * d, dtype=q.dtype, device=q.device) if out is None else out
    _attn_kernel[(b * h, -(-t // config[0]))](q, k, v, lengths, t, y, **_consts(h, dtype, config),
                                              num_warps=config[2])
    return y


@functools.lru_cache(maxsize=None)
def compile_ptx(heads: int, dtype: str, config: tuple) -> tuple[str, str, int]:
    """(entry name, PTX, shared memory bytes) of one configuration."""
    import triton
    from triton.experimental.gluon._runtime import GluonASTSource

    consts = _consts(heads, dtype, config)
    t = f"*{dtype}"
    signature = {"q": t, "k": t, "v": t, "lengths": "*i32", "T": "i32", "y": t}
    signature |= dict.fromkeys(consts, "constexpr")
    # TensorRT's and torch's buffers are at least 16-byte aligned: lets the loads and stores be vectorized
    aligned = {(k,): [["tt.divisibility", 16]] for k, s in enumerate(signature.values()) if s[0] == "*"}
    src = GluonASTSource(fn=_attn_kernel, signature=signature, constexprs=consts, attrs=aligned)
    kernel = triton.compile(src, options={"num_warps": config[2]})
    name = f"wgmma_attn_{dtype}_" + "_".join(str(int(c)) for c in config)
    ptx = kernel.asm["ptx"].replace(kernel.metadata.name, name)
    if "wgmma.mma_async" not in ptx:
        raise RuntimeError(f"{name} was compiled without wgmma")
    return name, ptx, kernel.metadata.shared


def register(heads: int) -> None:
    """Define the TensorRT plugin (once per process) for a model with this many heads."""
    global _HEADS, _REGISTERED
    _HEADS = heads
    if _REGISTERED:
        return
    import tensorrt as trt
    import tensorrt.plugin as trtp

    Desc = trtp.TensorDesc
    AOT = Tuple[Union[str, bytes], Union[str, bytes], trtp.KernelLaunchParams, trtp.SymExprs]

    def kind(x: Desc) -> str:
        return {trt.float16: "fp16", trt.float32: "fp32"}[x.dtype]

    @trtp.register(f"{NAMESPACE}::attn")
    def _desc(q: Desc, k: Desc, v: Desc, lengths: Desc) -> Tuple[Desc]:
        return (trtp.from_shape_expr((q.shape_expr[0], q.shape_expr[2], _HEADS * HEAD_DIM), q.dtype),)

    @trtp.autotune(f"{NAMESPACE}::attn")
    def _tune(q: Desc, k: Desc, v: Desc, lengths: Desc, outputs: Tuple[Desc]) -> List[trtp.AutoTuneCombination]:
        t = kind(q).upper()
        return [trtp.AutoTuneCombination(f"{t}, {t}, {t}, INT32, {t}", "LINEAR",
                                         list(range(1, len(TACTICS[kind(q)]) + 1)))]

    @trtp.aot_impl(f"{NAMESPACE}::attn")
    def _impl(q: Desc, k: Desc, v: Desc, lengths: Desc, outputs: Tuple[Desc], tactic: int) -> AOT:
        try:
            config = TACTICS[kind(q)][max(tactic, 1) - 1]
            name, ptx, shared = compile_ptx(_HEADS, kind(q), config)
            if shared > MAX_SHARED:
                raise RuntimeError(f"{name} needs {shared} bytes of shared memory")
            launch = trtp.KernelLaunchParams()
            launch.grid_x = q.shape_expr[0] * _HEADS
            launch.grid_y = trtp.cdiv(q.shape_expr[2], config[0])
            launch.block_x = 32 * config[2]
            launch.shared_mem = shared
            extra = trtp.SymIntExprs(1)
            extra[0] = trtp.SymInt32(q.shape_expr[2])
            return name, ptx, launch, extra
        except Exception:  # TensorRT reports only that the launch parameters could not be computed
            log.error("attn plugin:\n%s", traceback.format_exc())
            raise

    _REGISTERED = True
