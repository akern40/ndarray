# Benchmark notes

Current conclusions first. Benchmarks use divan through `codspeed-divan-compat` and live in
`crates/*/benches/`.

## Methodology rules

- Benchmark equivalent logical semantics, not implementation names.
- Keep construction outside the measured region.
- Assert correctness outside the measured region.
- Use `black_box` on benchmark inputs or composed views when the intended measurement is runtime-opaque
  access.
- Compare with upstream ndarray and raw slices even when the rewrite loses; the size and shape of the gap
  is design evidence.
- Treat local wall-clock numbers as indicative, not portable regression thresholds. CodSpeed CI is the
  stable comparison environment.

## Current iteration snapshot

Representative local medians for summing a 128 by 128 `u64` array, using a low-count local run:

| benchmark | median |
|---|---:|
| raw Rust contiguous slice iteration | ~1.19 µs |
| ndarray contiguous `.iter()` | ~1.18 µs |
| `SliceView::forward_iter()` contiguous | ~1.18 µs |
| `iter_with(SliceStridedTraversal)` contiguous | **~1.21 µs** |
| positional `.iter()` contiguous | ~65 µs |
| positional `.iter()` row-strided | ~68 µs |
| positional `.iter()` reversed axes | ~74 µs |
| positional `.iter()` reversed row-strided | ~68 µs |
| positional `.iter()` negative strides | ~65 µs |
| positional `.iter()` zero-stride broadcast-like layout | ~66 µs |
| positional `.iter()` blocked layout | ~87 µs |
| positional `.iter()` paged contiguous storage | ~69 µs |
| positional contiguous indexed iteration | ~56 µs |
| ndarray row-strided `.iter()` | ~1.92 µs |
| ndarray reversed-axes contiguous `.iter()` | ~5.72 µs |
| ndarray reversed row-strided `.iter()` | ~7.85 µs |

The exact values move with machine and benchmark noise. The ratios are the important evidence.

## What the measurements establish

### The generic positional pipeline dominates layout shape

Positional iteration is roughly flat across contiguous, strided, reversed, negative-stride, and
zero-stride layouts. That means the bottleneck is not primarily memory order or affine index arithmetic.
It is the repeated generic pipeline:

```text
layout offset
→ storage displacement from zero position
→ checked positional access
```

The pipeline performs redundant validation/bounds reasoning and prevents contiguous memory access from
being visible to the optimizer.

### Fold erosion is not the primary bottleneck

Manual `next()` loops and `.sum()` perform similarly for positional iteration. Improving `fold` forwarding
can still matter, but it is not the main cause of the roughly 50x contiguous gap.

### The plan abstraction can reach the fast-path ceiling

`iter_with(SliceStridedTraversal)` is approximately as fast as direct slice iteration for fully contiguous
slice-backed strided layouts. The overhead is therefore a property of the generic positional composition,
not an unavoidable cost of `ArrayBase` or plan dispatch.

### The current optimized plan is narrow

For row-strided layouts, `SliceStridedTraversal` falls back to positional traversal and remains at the
baseline cost. It does not yet exploit contiguous inner rows or runs. Whole-layout contiguity is useful but
insufficient as the only traversal capability.

### Paged storage needs cursor evidence

Paged contiguous positional iteration is close to slice positional iteration because the generic pipeline
dominates both. This makes paged storage a good second optimization target: a page-aware cursor should
show whether canonical positions and traversal cursors need to diverge.

### Indexed iteration is not free

Indexed positional iteration is somewhat faster than unindexed positional iteration in the local snapshot,
but both are orders of magnitude slower than contiguous memory iteration. Do not infer a final ordering
from this; the implementation is a correctness-oriented baseline.

## Historical performance facts that still matter

- Before contiguous fast paths existed, slice-backed logical iteration was roughly 48 µs for cases where
  upstream ndarray was roughly 1.3-8.7 µs. This established that full affine recomputation per element was
  unacceptable.
- A strided offset cursor with innermost-axis `fold` reduced that class of iteration to roughly 7-9 µs in
  the old concrete view implementation. Cursor state is therefore valuable, but the current generic
  composition pipeline has reintroduced dominant per-element position/access work.
- Direct backing-slice iteration repeatedly measures around 1.2-1.3 µs and is the contiguous ceiling for
  this benchmark shape.

These are retained as design lessons, not as a chronological record. See git history for exact historical
context.

## Next measurements needed

1. Stage-cost benchmarks separating offset generation, displacement, and access.
2. A run-oriented row-strided plan exploiting contiguous inner rows.
3. A paged cursor plan comparing canonical linear positions with page/offset cursor state.
4. Fold-forwarding experiments after cursor fusion, not before.
5. Mutable traversal benchmarks only after the aliasing/trusted-contract design exists.
