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
- Format benchmark tables with one capability or experiment per row and baseline columns such as
  `raw rust`, `ndarray baseline`, `{description of our code, before}`, and `{description of our code, after}`.
- Treat local wall-clock numbers as indicative, not portable regression thresholds. CodSpeed CI is the
  stable comparison environment.

## Post-pivot simplification snapshot

After the workspace was reduced to `nd-layout`, `nd-storage`, and `nd-core`, representative local medians
for summing a 128 by 128 `u64` strided slice-backed array were:

| capability | raw rust | ndarray baseline | before | after |
|---|---:|---:|---:|---:|
| contiguous unordered sum | ~1.30 µs | ~1.29 µs | ~32.5 µs | ~1.34 µs |
| reversed dense unordered sum | ~1.30 µs | ~5.71 µs | ~32.3 µs | ~1.34 µs |
| row-strided unordered sum | ~2.37 µs | ~1.98 µs | ~33.7 µs | ~2.32 µs |

The simplified iterator uses memory-order contiguous runs when available and positional cursor traversal
otherwise. Its order is intentionally unspecified. These measurements indicate that the simplified
implementation reaches the contiguous slice ceiling and matches the equivalent manual row-strided
traversal.

The sections below are pre-pivot measurements against machinery that has now been deleted or demoted.
Retain them as design evidence, not as descriptions of the current API.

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

## Vector-of-lanes probe: `3 × N` norms

A separate benchmark computes one Euclidean norm for each vector in a vector-major logical `3 × N` array
with strides `(1, 3)`, for `N = 16_384` `f32` vectors. The measured operation includes mapping every lane
and collecting the `N` results into a new `Vec<f32>`; input and composed-view construction are outside the
measured region.

Representative local medians after consuming every lane plan through the shared `RefLane`
sequence interface:

| benchmark | median |
|---|---:|
| raw component-major x/y/z slices | ~3.27 µs |
| rewrite fixed-width dense lanes (`SliceFixedLanes::<3>`) | **~3.92 µs** |
| raw vector-major `as_chunks::<3>()` | ~3.92 µs |
| raw chunks hidden behind a custom iterator wrapper | ~11.8 µs |
| nalgebra `Matrix3xX::column_iter().norm()` | ~16.1 µs |
| ndarray `axis_iter` over columns | ~30.3 µs |
| ndarray `lanes` along the coordinate axis | ~30.3 µs |
| rewrite dynamic-width dense lanes (`SliceDenseLanes`) | ~28.7 µs |
| rewrite per-lane contiguous-run cursor (`ContiguousLanes`) | ~42.8 µs |
| rewrite dynamic affine lanes (`AffineLanes`) | ~77.1 µs |
| rewrite nested positional lanes (`PositionalLanes`) | ~94.7 µs |
| rewrite direct positional element access | ~178 µs |

The exact values move with machine and benchmark noise. The ratios are the important evidence.

This probe now gives direct empirical support for the traversal-strength hierarchy:

1. Nested positional lanes roughly halve the cost of direct positional element access, but remain far from
   memory-aware traversal.
2. Replacing per-element multiplicative affine recomputation with running affine cursors gives only a
   modest improvement. Checked displacement and positional access still dominate that level of the ladder.
3. Discovering contiguous lane interiors and using per-lane slice access improves performance further, but
   per-lane displacement and range validation remain expensive when each lane contains only three elements.
4. Bulk dynamic-width dense lanes match upstream ndarray's lane performance without knowing the lane width
   at compile time. Runtime evidence is enough to reach a useful dynamic fast path.
5. Fixed-width refinement is the dramatic small-vector win. Validating once that the dynamic lane width is
   three and returning concrete `slice::Iter<[f32; 3]>` reaches the raw `as_chunks::<3>()` ceiling. The
   outer lane count remains dynamic.
6. The shared `RefLane` consumer abstraction does not erase that win. The benchmark now uses one generic
   lane-norm consumer for positional, affine, contiguous, dynamic-dense, and fixed-width plans. Because
   each instantiation remains monomorphized over the concrete lane representation, fixed-width lanes still
   reach the raw fixed-chunk ceiling. Representation-aware consumption and representation-preserving
   production are compatible.
7. Component-major x/y/z memory is still slightly faster than vector-major contiguous triples for this
   batch norm kernel. Contiguous small lanes are important, but lane orientation should not be assumed to
   be universally optimal.
8. nalgebra's statically known row count helps it beat dynamic-width lane iteration substantially, while
   remaining well above the concrete fixed-chunk ceiling. This is evidence that static small widths are
   valuable refinements, not prerequisites for respectable dynamic performance.
9. The custom-iterator wrapper comparison still shows the stable-Rust collection wall. Hiding a slice
   iterator behind a user-defined iterator with exact `size_hint` and forwarded `fold` loses the standard
   library's internal trusted-length/specialized collection behavior. Strong concrete producer types must
   survive through consumption, or consumers must become representation-aware.


## Adaptive run-iteration snapshot

Representative local medians from the normalized run-cursor experiment, again for a 128 by 128 `u64` array:

| benchmark | median |
|---|---:|
| raw Rust contiguous slice sum | ~1.27 µs |
| positional contiguous sum | ~32.5 µs |
| `SliceStridedTraversal` contiguous sum | ~1.26 µs |
| `SliceStridedRunTraversal` contiguous sum | **~1.27 µs** |
| positional row-strided sum | ~33.7 µs |
| `SliceStridedTraversal` row-strided sum | ~72.7 µs |
| `SliceStridedRunTraversal` row-strided sum | **~2.25 µs** |
| ndarray row-strided sum | ~1.98 µs |
| positional reversed-axes sum | ~32.3 µs |
| `SliceStridedRunTraversal` reversed-axes sum | **~1.30 µs** |
| ndarray reversed-axes sum | ~5.71 µs |

The reversed-axes comparison is semantic evidence as well as performance evidence: the adaptive run iterator
exploits unspecified-order traversal by using memory order, while upstream ndarray's default iterator and the
rewrite's positional baseline retain logical-index order.

Collection measurements from the same experiment:

| benchmark | median |
|---|---:|
| raw Rust contiguous slice collection/copy | ~2.58 µs |
| positional contiguous collect | ~70.7 µs |
| `SliceStridedRunTraversal` contiguous collect | ~32.8 µs |
| `SliceStridedRunTraversal` row-strided collect | ~34.3 µs |

The collection results do not contradict the fold results. They isolate the stable-Rust custom-iterator
collection wall: even when the adaptive iterator knows its exact length and its fold reaches slice speed,
`collect::<Vec<_>>()` cannot use the standard library's internal trusted-length specialization.

## Adaptive lane snapshot

Representative local medians for the existing vector-major `3 × 16_384` `f32` norm benchmark:

| benchmark | median |
|---|---:|
| raw vector-major `as_chunks::<3>()` collect | ~4.0-4.4 µs |
| fixed-width `SliceFixedLanes::<3>` collect | ~4.1 µs |
| dynamic dense `SliceDenseLanes` collect | ~29.7 µs |
| adaptive `SliceStridedLanes` collect | ~53.8 µs |
| dynamic dense `SliceDenseLanes` fold/sum | ~29.0 µs |
| adaptive `SliceStridedLanes` fold/sum | **~29.0 µs** |
| contiguous per-lane `ContiguousLanes` collect | ~44.4 µs |

The fold/collect split is the central finding. In fold-style consumption, the adaptive outer implementation
matches once on its dense representation and constructs contiguous lane variants inside that branch; after
inlining, representation information survives and adaptive lanes reach the dynamic dense ceiling. In
pull-style collection, every `next()` returns the same enum type without static variant information, so the
consumer repeatedly crosses a representation boundary. Adaptive dynamic lanes are therefore not a complete
substitute for representation-preserving lane types, especially for small lanes.

This is also evidence that internal-versus-external iteration is not merely a stylistic choice. Push-style
terminal consumption can preserve runtime-selected representation information that pull-style iteration
erases. The ergonomic cost is greatest for lanes because their item types differ; element iteration has a
uniform item type and is much more amenable to adaptive pull iterators.

## Storage-generic short-run snapshot

The first storage-generic run executor experiment compared strided traversal over slice storage and paged
storage. Representative local medians for a contiguous 128 by 128 `u64` array with page length 97:

| benchmark | median |
|---|---:|
| paged positional fold/sum | ~34.7 µs |
| paged shared run traversal fold/sum | **~2.58 µs** |
| paged shared run traversal manual `next` sum | ~34.0 µs |
| paged shared run traversal collect | ~36.3 µs |
| slice shared run traversal contiguous fold/sum | ~1.34 µs |
| slice shared run traversal row-strided fold/sum | ~2.42 µs |

The result is evidence that one executor can compose strided layout evidence with multiple short-run storage
implementations without regressing the original slice fast path. It is also unusually direct evidence for
internal iteration: `fold` consumes whole page-local runs internally and is more than ten times faster than
positional access, while repeated external `next` calls through the same custom iterator remain at positional
cost. Collection remains at the custom-iterator wall.

A direct storage-level comparison of short-run access versus separate contiguous-length measurement plus
exact-run access found no decisive performance difference. Short-run access currently survives because it is
the smaller composition contract, not because it was shown to be faster.

## Next measurements needed

1. Stage-cost benchmarks separating offset generation, displacement, and access.
2. Gapped contiguous-lane measurements on row-strided matrices, where per-lane runs are the intended path.
3. A paged cursor plan comparing canonical linear positions with page/offset cursor state.
4. Trusted-length or representation-aware collection experiments for custom lane cursors.
6. Mutable traversal benchmarks only after the aliasing/trusted-contract design exists.
