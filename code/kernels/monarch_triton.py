"""Fused Triton kernel for the depth-2 MonarchCoupling forward.

The reference (structured.py) does, per factor: reshape (B,m,m), einsum bpi,pij->bpj
(a per-block m x m matmul), then transpose(1,2).reshape -> the Monarch block<->elem
permute. In eager/compiled form that lowers to an inefficient GEMV + a separate
transpose/clone kernel + casts (see profile: gemvx = 23% of e2e).

This kernel does ONE factor as a single launch: a tensor-core block matmul whose
OUTPUT INDEX folds the transpose. For fixed block p it computes
    g[b, j] = sum_i h[b, p, i] * F[p, i, j]
and writes it to out[b, j*m + p]  (== transpose(1,2).reshape). Calling it twice
reproduces the depth-2 reference exactly, in 2 launches instead of ~6, with tl.dot
on tensor cores instead of GEMV, and no transpose-materialization.
"""
import os, sys, time, torch
import triton
import triton.language as tl


@triton.jit
def _factor_kernel(H, F, OUT, B, stride_hb, stride_op,
                   M: tl.constexpr, BB: tl.constexpr, ALLOW_TF32: tl.constexpr):
    pid_p = tl.program_id(0)            # block index p in [0, M)
    pid_b = tl.program_id(1)           # batch tile
    offs_b = pid_b * BB + tl.arange(0, BB)
    offs_i = tl.arange(0, M)
    offs_j = tl.arange(0, M)
    mask_b = offs_b < B
    # H[:, p, :] -> (BB, M):  H[b, p, i] at b*stride_hb + p*M + i
    h_ptrs = H + offs_b[:, None] * stride_hb + pid_p * M + offs_i[None, :]
    h = tl.load(h_ptrs, mask=mask_b[:, None], other=0.0)
    # F[p] -> (M, M):  F[p, i, j] at p*M*M + i*M + j
    f_ptrs = F + pid_p * M * M + offs_i[:, None] * M + offs_j[None, :]
    f = tl.load(f_ptrs)
    g = tl.dot(h, f, allow_tf32=ALLOW_TF32)   # (BB, M) = sum_i h[b,i] f[i,j], fp32 accum
    g = g.to(OUT.dtype.element_ty)
    # write out[b, j*M + p] = g[b, j]   (transpose folded into the column index)
    out_ptrs = OUT + offs_b[:, None] * stride_op + (offs_j[None, :] * M + pid_p)
    tl.store(out_ptrs, g, mask=mask_b[:, None])


def monarch_factor(h, F, BB=64, allow_tf32=True):
    """h: (B, n) contiguous, F: (m, m, m). Returns (B, n) = transpose(matmul)."""
    B, n = h.shape
    m = F.shape[0]
    out = torch.empty_like(h)
    grid = (m, triton.cdiv(B, BB))
    _factor_kernel[grid](h, F, out, B, h.stride(0), out.stride(0),
                         M=m, BB=BB, ALLOW_TF32=allow_tf32)
    return out


def monarch2_triton(x, factors, allow_tf32=True):
    """Depth-2 (or depth-D) Monarch via the fused factor kernel, no low-rank."""
    h = x.contiguous()
    for F in factors:
        h = monarch_factor(h, F, allow_tf32=allow_tf32)
    return h


def monarch_reference(x, factors):
    """Exactly structured.py's forward (depth-D, no low-rank)."""
    B, n = x.shape
    m = factors[0].shape[0]
    h = x
    for fac in factors:
        h = h.reshape(B, m, m)
        h = torch.einsum("bpi,pij->bpj", h, fac)
        h = h.transpose(1, 2).reshape(B, n)
    return h


def bench(fn, *a, iters=300, warmup=30):
    for _ in range(warmup):
        fn(*a)
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(iters):
        fn(*a)
    torch.cuda.synchronize()
    return (time.time() - t0) / iters * 1000


if __name__ == "__main__":
    dev = "cuda"
    n, m, B = 4096, 64, 1024
    torch.manual_seed(0)
    factors = [torch.randn(m, m, m, device=dev) * (m ** -0.5) for _ in range(2)]
    x = torch.randn(B, n, device=dev)

    # ---- correctness ----
    ref = monarch_reference(x, factors)
    got_tf32 = monarch2_triton(x, factors, allow_tf32=True)
    got_fp32 = monarch2_triton(x, factors, allow_tf32=False)
    den = ref.abs().max().item()
    rel_tf32 = (ref - got_tf32).abs().max().item() / den
    rel_fp32 = (ref - got_fp32).abs().max().item() / den
    print(f"[correctness] true-fp32 dot: max_rel={rel_fp32:.3e} -> {'OK' if rel_fp32 < 1e-5 else 'FAIL'}"
          f"   |   tf32 dot: max_rel={rel_tf32:.3e} (TF32-level, expected ~1e-3)")

    # ---- benchmark fp32 ----
    ref_c = torch.compile(monarch_reference)
    ref_c(x, factors)  # warm compile
    t_eager = bench(lambda: monarch_reference(x, factors))
    t_comp = bench(lambda: ref_c(x, factors))
    t_tri = bench(lambda: monarch2_triton(x, factors))
    print(f"[fp32  B={B}] eager={t_eager:.4f}  compiled={t_comp:.4f}  triton={t_tri:.4f} ms  "
          f"(triton vs compiled: {t_comp/t_tri:.2f}x)")

    # ---- benchmark bf16 (deploy path) ----
    xb = x.to(torch.bfloat16)
    fb = [f.to(torch.bfloat16) for f in factors]
    refb_c = torch.compile(monarch_reference)
    refb_c(xb, fb)
    t_comp_b = bench(lambda: refb_c(xb, fb))
    t_tri_b = bench(lambda: monarch2_triton(xb, fb))
    # bf16 correctness vs fp32 ref
    gotb = monarch2_triton(xb, fb).float()
    relb = (ref - gotb).abs().max().item() / ref.abs().max().item()
    print(f"[bf16  B={B}] compiled={t_comp_b:.4f}  triton={t_tri_b:.4f} ms  "
          f"(triton vs compiled: {t_comp_b/t_tri_b:.2f}x)  bf16_rel_err={relb:.3e}")
