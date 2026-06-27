"""Sub-quadratic structured coupling operators for Kuramoto dynamics.

The dense coupling K (n x n) makes the coupling term cost O(n^2) per step. The
velocity only ever uses K through `weighted = x @ K.T` (x = sin/cos of the phases),
so K can be ANY learnable linear operator on R^n -- and a structured one with a fast
matvec turns the dominant cost sub-quadratic. (K's diagonal is dynamically irrelevant:
the j=i term K_ii*sin(0)=0, so we lose nothing by not having an explicit diagonal.)

MonarchCoupling: a depth-D product of square Monarch factors. Each factor is a
block-diagonal matmul (sqrt(n) blocks of sqrt(n) x sqrt(n)) followed by the Monarch
block<->element transpose. One factor is O(n^1.5) params and MACs; depth D gives
O(D * n^1.5) -- vs O(n^2) dense. For n=16384 a single factor is ~128x fewer MACs.
A depth-2 product is, per Dao et al. (Monarch, 2022), expressive enough to capture a
broad class of structured transforms while remaining full-rank-capable.

Optional low-rank residual: a global rank-r channel `(x @ V) @ U.T` added to the
Monarch product. The block-local Monarch factors can only mix within sqrt(n)-blocks
per factor; a low-rank term adds a cheap O(n*r) global communication path that captures
the rank-concentrated structure Monarch misses. The sum (Monarch + low-rank), trained
jointly, is a strictly larger function class than either alone -- which is the point:
fitting a *fixed* trained K with either structure in isolation fails (>96% error), but
co-training both from scratch lets each cover the other's blind spot. U is zero-init
(LoRA-style) so the operator starts as pure Monarch and grows the global channel only
as the loss demands. Cost stays sub-quadratic: O(D * n^1.5 + n*r) params and MACs.
"""
from __future__ import annotations
import torch
from torch import Tensor, nn


class MonarchCoupling(nn.Module):
    """Learnable depth-D square-Monarch operator R^n -> R^n with a fast matvec."""

    def __init__(
        self, n: int, *, depth: int = 2, init_scale: float = 1.0, lowrank: int = 0
    ) -> None:
        super().__init__()
        m = int(round(n ** 0.5))
        if m * m != n:
            raise ValueError(f"MonarchCoupling needs n a perfect square, got n={n} (sqrt={m}).")
        self.n = int(n)
        self.m = m          # block count == block size (square Monarch)
        self.depth = int(depth)
        self.lowrank = int(lowrank)
        # Match the dense init variance (dense K ~ N(0, n^-1)); each factor block is
        # m x m, and D factors compose. With std = init_scale * m^-0.5 each factor maps
        # unit-variance input to ~init_scale^2 variance, so the product is depth-invariant
        # in scale -- depth-3 needs no init change from depth-2.
        std = init_scale * (self.m ** -0.5)
        self.factors = nn.ParameterList(
            [nn.Parameter(torch.randn(self.m, self.m, self.m) * std) for _ in range(self.depth)]
        )
        # Optional global low-rank residual (x @ V) @ U.T. U zero-init (LoRA-style): the
        # residual contributes exactly 0 at init, so the operator starts as pure Monarch.
        if self.lowrank > 0:
            self.V = nn.Parameter(torch.randn(self.n, self.lowrank) * (self.n ** -0.5))
            self.U = nn.Parameter(torch.zeros(self.n, self.lowrank))

    @property
    def num_params(self) -> int:
        return self.depth * self.m ** 3 + (2 * self.n * self.lowrank if self.lowrank > 0 else 0)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the structured operator along the last dim. x: (..., n) -> (..., n)."""
        lead = x.shape[:-1]
        x2 = x.reshape(-1, self.n)                      # (B, n)
        B = x2.shape[0]
        h = x2
        for fac in self.factors:
            h = h.reshape(B, self.m, self.m)            # (B, block, elem)
            h = torch.einsum("bpi,pij->bpj", h, fac)    # per-block (m x m) mix
            h = h.transpose(1, 2).reshape(B, self.n)    # Monarch permute (block<->elem) + flatten
        if self.lowrank > 0:
            h = h + (x2 @ self.V) @ self.U.t()          # global rank-r residual
        return h.reshape(*lead, self.n)
