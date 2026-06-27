"""Fused per-step velocity for the Monarch model -- the WHOLE RHS, not just coupling.

Model formula (depth-2 Monarch, no low-rank):
    s = sin(theta); c = cos(theta)
    ws = Monarch(s) * kscale ;  wc = Monarch(c) * kscale
    vel = omega + c*ws - s*wc

Fusions vs the stock path:
  * sin/cos computed INSIDE factor-1 (no separate trig kernels, no bf16 cast kernels)
  * block<->elem transpose folded into the store (no clone/transpose kernels)
  * tensor-core tl.dot instead of GEMV
  * kscale + the omega + c*ws - s*wc recombine done in ONE epilogue kernel
This collapses ~10 launches/step to 5 and removes the cast traffic the profile flagged.
"""
import os, sys, time, torch
import triton
import triton.language as tl


@triton.jit
def _factor1_trig_kernel(THETA, F, OUT, B, stride_b, stride_op,
                         M: tl.constexpr, BB: tl.constexpr, TRIG: tl.constexpr,
                         ALLOW_TF32: tl.constexpr):
    """h = sin(theta) or cos(theta) computed on load; then factor-1 matmul+transpose."""
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_b = pid_b * BB + tl.arange(0, BB)
    offs_i = tl.arange(0, M)
    offs_j = tl.arange(0, M)
    mask_b = offs_b < B
    th = tl.load(THETA + offs_b[:, None] * stride_b + pid_p * M + offs_i[None, :],
                 mask=mask_b[:, None], other=0.0).to(tl.float32)
    h = tl.sin(th) if TRIG == 0 else tl.cos(th)
    f = tl.load(F + pid_p * M * M + offs_i[:, None] * M + offs_j[None, :])
    g = tl.dot(h.to(f.dtype), f, allow_tf32=ALLOW_TF32).to(OUT.dtype.element_ty)
    tl.store(OUT + offs_b[:, None] * stride_op + (offs_j[None, :] * M + pid_p), g,
             mask=mask_b[:, None])


@triton.jit
def _factor_kernel(H, F, OUT, B, stride_b, stride_op,
                   M: tl.constexpr, BB: tl.constexpr, ALLOW_TF32: tl.constexpr):
    pid_p = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_b = pid_b * BB + tl.arange(0, BB)
    offs_i = tl.arange(0, M)
    offs_j = tl.arange(0, M)
    mask_b = offs_b < B
    h = tl.load(H + offs_b[:, None] * stride_b + pid_p * M + offs_i[None, :],
                mask=mask_b[:, None], other=0.0)
    f = tl.load(F + pid_p * M * M + offs_i[:, None] * M + offs_j[None, :])
    g = tl.dot(h, f, allow_tf32=ALLOW_TF32).to(OUT.dtype.element_ty)
    tl.store(OUT + offs_b[:, None] * stride_op + (offs_j[None, :] * M + pid_p), g,
             mask=mask_b[:, None])


@triton.jit
def _recombine_kernel(THETA, WS, WC, OMEGA, OUT, B, N, kscale,
                      stride_b, BLK: tl.constexpr):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = pid * BLK + tl.arange(0, BLK)
    mask = offs < N
    base = pid_b * stride_b + offs
    th = tl.load(THETA + base, mask=mask, other=0.0).to(tl.float32)
    ws = tl.load(WS + base, mask=mask, other=0.0).to(tl.float32) * kscale
    wc = tl.load(WC + base, mask=mask, other=0.0).to(tl.float32) * kscale
    om = tl.load(OMEGA + offs, mask=mask, other=0.0)
    vel = om + tl.cos(th) * ws - tl.sin(th) * wc
    tl.store(OUT + base, vel.to(OUT.dtype.element_ty), mask=mask)


def _factor(h, F, BB=64, tf32=True):
    B, n = h.shape
    m = F.shape[0]
    out = torch.empty_like(h)
    _factor_kernel[(m, triton.cdiv(B, BB))](h, F, out, B, h.stride(0), out.stride(0),
                                            M=m, BB=BB, ALLOW_TF32=tf32)
    return out


def _factor1_trig(theta, F, trig, BB=64, tf32=True):
    B, n = theta.shape
    m = F.shape[0]
    out = torch.empty_like(theta)
    _factor1_trig_kernel[(m, triton.cdiv(B, BB))](theta, F, out, B, theta.stride(0),
                                                  out.stride(0), M=m, BB=BB,
                                                  TRIG=trig, ALLOW_TF32=tf32)
    return out


def fused_velocity(theta, F1, F2, omega, kscale, tf32=True):
    theta = theta.contiguous()
    ws = _factor(_factor1_trig(theta, F1, 0, tf32=tf32), F2, tf32=tf32)   # Monarch(sin)
    wc = _factor(_factor1_trig(theta, F1, 1, tf32=tf32), F2, tf32=tf32)   # Monarch(cos)
    B, N = theta.shape
    out = torch.empty_like(theta)
    BLK = 1024
    _recombine_kernel[(triton.cdiv(N, BLK), B)](theta, ws, wc, omega, out, B, N,
                                                float(kscale), theta.stride(0), BLK=BLK)
    return out


def ref_velocity(theta, F1, F2, omega, kscale):
    B, n = theta.shape
    m = F1.shape[0]
    def mon(x):
        h = x
        for fac in (F1, F2):
            h = h.reshape(B, m, m)
            h = torch.einsum("bpi,pij->bpj", h, fac)
            h = h.transpose(1, 2).reshape(B, n)
        return h
    s, c = torch.sin(theta), torch.cos(theta)
    ws, wc = mon(s) * kscale, mon(c) * kscale
    return omega + c * ws - s * wc


def bench(fn, iters=300, warm=30):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


if __name__ == "__main__":
    dev = "cuda"
    n, m, B = 4096, 64, 1024
    torch.manual_seed(0)
    F1 = torch.randn(m, m, m, device=dev) * (m ** -0.5)
    F2 = torch.randn(m, m, m, device=dev) * (m ** -0.5)
    theta = torch.randn(B, n, device=dev) * 3.0
    omega = torch.randn(n, device=dev)
    ks = 0.7

    ref = ref_velocity(theta, F1, F2, omega, ks)
    got = fused_velocity(theta, F1, F2, omega, ks, tf32=False)
    rel = (ref - got).abs().max().item() / ref.abs().max().item()
    print(f"[velocity correctness] true-fp32 max_rel={rel:.3e} -> {'OK' if rel < 1e-5 else 'FAIL'}")

    refc = torch.compile(ref_velocity)
    refc(theta, F1, F2, omega, ks)
    t_comp = bench(lambda: refc(theta, F1, F2, omega, ks))
    t_fus = bench(lambda: fused_velocity(theta, F1, F2, omega, ks))
    print(f"[fp32 B={B}] compiled-velocity={t_comp:.4f}  fused-kernel={t_fus:.4f} ms  "
          f"({t_comp/t_fus:.2f}x)")

    tb = theta.to(torch.bfloat16); F1b = F1.to(torch.bfloat16); F2b = F2.to(torch.bfloat16); omb = omega.to(torch.bfloat16)
    refcb = torch.compile(ref_velocity); refcb(tb, F1b, F2b, omb, ks)
    t_comp_b = bench(lambda: refcb(tb, F1b, F2b, omb, ks))
    t_fus_b = bench(lambda: fused_velocity(tb, F1b, F2b, omb, ks))
    relb = (ref - fused_velocity(tb, F1b, F2b, omb, ks).float()).abs().max().item() / ref.abs().max().item()
    print(f"[bf16 B={B}] compiled-velocity={t_comp_b:.4f}  fused-kernel={t_fus_b:.4f} ms  "
          f"({t_comp_b/t_fus_b:.2f}x)  bf16_rel={relb:.3e}")
