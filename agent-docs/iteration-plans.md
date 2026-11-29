# Iteration and traversal plans

Current conclusions first. This file covers element traversal now and captures the intended direction for
subarray and multi-array traversal.

## Semantic baseline

Shared element iteration is an unordered occurrence traversal:

- exactly one occurrence is yielded for each logical element;
- multiplicity is preserved, including repeated occurrences caused by aliased offsets;
- order is unspecified;
- no element occurrence may be skipped or duplicated beyond the multiplicity implied by the logical index
  space.

Tests should compare sorted multisets or otherwise order-independent properties unless the API under test
explicitly promises order.

This decision is architectural, not incidental. Ordered logical traversal would invalidate many otherwise
correct storage-order, blocked, vectorized, or parallel implementations. Ordered traversal can exist as a
separate, more constrained mode.

`indexed_iter` currently enumerates logical indices through `IndexSpace::indices` and pairs each index
with its element. Whether indexed iteration semantically promises logical order is unresolved. Do not use
its current implementation as proof of the final contract.

## Why plans exist

The naive desirable Rust design would provide a generic positional traversal and then more specialized
implementations for particular storage/layout pairs. Stable Rust cannot express that overlapping
specialization hierarchy. Coherence also prevents downstream users from implementing foreign traits when
both storage and layout types are foreign.

Traversal plans avoid both problems. A plan is a local type implementing a traversal trait for a chosen
storage/layout pair:

```rust
trait RefTraversal<S: RefAccess, L: Layout> {
    type Iter<'a>: Iterator<Item = S::Ref<'a>>
    where
        S: 'a,
        L: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a S,
        layout: &'a L,
        zero_position: &'a S::Position,
    ) -> Self::Iter<'a>
    where
        Self: 'a;
}
```

The exact signature may evolve, but the important properties are:

- the plan type is the implementation target;
- plans are consumed by value, so they may carry runtime state or backend handles;
- multiple plans may apply to the same pair without overlapping impls;
- downstream users can define local plan types even for foreign storage and layout types;
- explicit selection avoids hidden priority rules.

`PositionalTraversal` is the permanent baseline. It uses layout offsets, storage displacement, and checked
positional access. It is simple, generic, and semantically close to the composition invariant. It is not
expected to be fast.

`ArrayBase::iter()` remains the convenient default and currently delegates to the positional baseline.
`iter_with(plan)` selects an explicit plan. Automatic selection is deferred.

## Current optimized evidence

`SliceStridedTraversal` implements shared traversal for `SliceStorage` plus `StridedLayout`:

- if the layout is fully forward-contiguous and the backing range exists, it iterates the backing slice;
- otherwise it falls back to positional traversal;
- its public iterator type is a struct wrapper hiding an internal contiguous/positional enum;
- it forwards `fold` so contiguous iteration preserves slice-vectorization behavior.

For a 128 by 128 contiguous `u64` array, this reaches the same performance range as direct slice and
upstream ndarray iteration, roughly 1.3 microseconds versus roughly 67 microseconds for the positional
baseline. This proves that explicit pair-specific optimization can reach the fast-path ceiling. It does
not yet prove anything about automatic selection or broader layout coverage.

A downstream integration test defines a local plan type implementing the foreign traversal trait for
upstream storage/layout types. That is the crucial coherence property and should remain covered.

## Lessons from the first slice

1. Plan types are a practical stable-Rust substitute for specialization.
2. Lifetime ordering bounds matter. Backing lifetimes, borrow lifetimes, and iterator lifetimes must be
   stated explicitly; downstream implementations exposed friction that opaque examples hid.
3. Public associated iterator types need encapsulation. An exposed enum makes its variants public API, so
   implementation-changing variants should live inside a struct.
4. Fold forwarding is semantically invisible but performance-critical. Many Rust operations are fold-based
   even when written as `.sum()` or similar adapters.
5. Plans should be values, not just type tags. Runtime-configured backend plans are expected later,
   especially for operations such as matrix multiplication.

## Keep the implementation matrix small

Parallelism must not become its own required planning axis alongside layout and storage. Every required
axis multiplies implementations. The central pairing should remain:

```text
layout traversal capability × storage access capability
```

A future optional marker such as “this plan can split or parallelize” may be useful, but it is not settled
and should not become mandatory. Parallel execution is one possible consumption strategy for suitable
traversal structure, not a separate obligation every implementor must satisfy.

Likewise, avoid copying ndarray's scattered API shape. Parallel lanes should not require a producer to be
zipped before it can be parallelized. Producer/subarray traversal should expose the necessary structure
more directly.

## Traversal strength hierarchy

Traversal optimization should be understood as a ladder of increasingly strong runtime or compile-time
structure. Static shape is an optional refinement near the top of the ladder, not the foundation of the
design.

1. Fully general positional traversal: index to offset to position to checked access. This is the universal
   correctness baseline and makes no structural assumptions.
2. Dynamic affine cursors: offsets advance by runtime strides, avoiding repeated affine recomputation even
   when no contiguous memory exists.
3. Dynamically contiguous lanes or runs: runtime evidence establishes facts such as unit inner stride,
   forward order, exact runtime lane lengths, or contiguous inner rows. Dynamic-length slice access can be
   fast without any compile-time shape knowledge.
4. Dense lane sequences: runtime evidence establishes that lanes are adjacent in lane order and together
   form one contiguous span, allowing bulk decomposition rather than per-lane positional validation.
5. Fixed-width refinement: a user or plan asks for a specific lane width `K`; runtime validation proves that
   the dynamic lane length is `K`, after which lane items can become fixed types such as `&[T; K]`. The
   outer lane count remains dynamic.
6. Fully static layout representations: shapes, strides, or canonical relationships are encoded in types
   from the beginning, removing validation and preserving facts through generic transformations.

Runtime exactness is orthogonal to compile-time shape. Exact runtime lane counts enable exact allocation,
and dynamic-length contiguous memory can still vectorize well. Fixed small widths mainly enable
small-vector-style unrolling and typed lane items.

Capability composition should follow this ladder. Missing facts mean graceful fallback to a weaker producer,
not failure. Static facts strengthen producers where available but must not become mandatory.

## Capability layer below plans

Plans are the escape hatch, but bespoke plans for every pair would recreate the combinatorial explosion.
Reusable hooks are needed below them.

Likely layout-side capabilities include:

- absolute offset enumeration;
- relative movement or cursor advancement;
- contiguous logical or memory-order runs;
- axis-aware movement;
- splitting structure for parallel consumption.

Likely storage-side capabilities include:

- positional cursors;
- contiguous memory ranges;
- page-aware or chunk-aware cursors;
- vector/decoding access;
- splitting or partitioning support.

A generic plan can then fuse, for example, layout run structure with storage contiguous-range access.
A fully bespoke plan remains available when those reusable capabilities are insufficient.

Canonical positions and traversal cursors may need to be distinct. Canonical positions support random
access, validation, and composition invariants. Cursors support incremental traversal and may cache
representation-specific state such as the current page.

## Directions implied by ndarray

Upstream ndarray distinguishes ordered iterators from unordered multidimensional producers. That basic
distinction is worth preserving conceptually:

```text
element traversal
  yields shared refs, mutable refs, values, or indexed elements

outer/subarray traversal
  yields array views or other array-like compositions

multi-producer traversal
  yields lockstep tuples from multiple aligned compositions
```

Subarray traversal can be viewed as an outer traversal whose items are inner array-like compositions.
Lanes, rows, columns, axis subviews, chunks, exact chunks, windows, and axis windows should therefore be
variations of producer geometry rather than unrelated iterator types.

Overlap structure matters:

- lanes, axis subviews, axis chunks, and exact chunks can have mutable variants because yielded subarrays
  are disjoint;
- overlapping windows cannot safely have mutable iterators;
- multiplicity of elements is not enough; mutable subarray traversal requires disjointness of yielded
  regions.

## Producer adapter interface

A future nd-producer surface should aim for the ergonomic clarity of `itertools`: lazy producers that
compose through small adapters and consumers with familiar iterator-like behavior. Element iterators may
already interoperate with `itertools` because they implement `Iterator`; the open design problem is the
multidimensional producer layer, where geometry-aware adapters and consumers need analogous composition
without recreating ndarray's scattered API. Treat `itertools` as ergonomic evidence, not as a specification.
Order-sensitive adapters need explicit scrutiny because shared element iteration is unordered: ordinary
`Iterator` adapters compose mechanically, but operations such as `enumerate`, positional `take`, or
order-dependent folding cannot acquire logical-order meaning from unordered traversal.

## Lending iterators

Subarray traversal often needs items that borrow from the iterator or cursor state. Ordinary Rust
`Iterator` cannot express that generally. Rust appears to be moving toward native lending-iterator
support, and this design should aim to support lending iteration rather than work around its absence in a
way that becomes permanent.

Do not force all subarray producers into owning or backing-lifetime view types merely to satisfy ordinary
`Iterator`. Preserve enough internal structure for lending item types, especially mutable disjoint lanes
and chunks.

## Layout normalization and coalescing

General affine-layout traversal needs a layout-algebra layer beyond axis factorization. For strided layouts,
runtime planning should be able to normalize negative or inverted axes, order axes by memory stride when
unordered traversal permits it, and merge or coalesce adjacent axes when their lengths and strides tile memory
without gaps. Coalescing can reduce a multidimensional traversal to a shorter loop nest, nested contiguous
runs, or ideally one contiguous span. Lane density is a special case of this algebra rather than a separate
rank-two trick. Arbitrary-rank traversal and lane planning should both be expressed in terms of this
normalization, ordering, merging, and coalescing machinery.

## Lane capability experiment

The first lane experiment originally existed in `nd-core` for `StridedLayout<2>`; after the crate reorganization, generic lane traits live in `nd-core`, storage-generic strided lane implementations live in `nd-strided-layout`, and slice×strided implementations live in `nd-array`. The important semantic correction
is that lanes are persistent rank-one sequence-like views, not stateful iterators. The initial consumer-side
capability is `RefLane`:

```text
len()
get(index) -> Option<lane reference>
iter() -> repeatable shared cursor
```

`is_empty()` is derived from `len()`. This makes random access and repeated iteration coherent. Positional
and affine lane implementations therefore now consist of persistent lane views plus separate cursor types:
`PositionalLane`/`PositionalLaneCursor` and `AffineLane`/`AffineLaneCursor`. The cursor remains stateful;
the lane itself does not.

The experiment immediately caught a semantic bug in the weaker plans. Positional and affine random access
initially delegated directly to storage displacement, so `lane.get(lane.len())` could read the first
element of the next lane if storage happened to contain it. Slice-like random access must first check the
logical lane bound. Producer evidence about memory is not enough; the lane abstraction itself has semantic
invariants.

The current producer ladder is:

- `PositionalLanes`: a nested positional correctness baseline. Its outer iterator yields persistent
  positional lane views, and each lane uses multiplicative affine offset computation, displacement, and
  checked access per element.
- `AffineLanes`: replaces multiplicative offset recomputation with running affine cursors inside and
  between lanes while retaining checked displacement and positional access.
- `ContiguousLanes`: uses runtime evidence that lane interiors have unit stride and yields one contiguous
  storage run per lane through `RefRunAccess`.
- `SliceDenseLanes`: uses runtime evidence that contiguous lanes are densely packed and returns the concrete
  standard `slice::ChunksExact` iterator over runtime-width lanes.
- `SliceFixedLanes<K>`: validates once that dense runtime-width lanes have width `K` and returns the
  concrete standard `slice::Iter<[T; K]>` iterator.

All five lane representations implement `RefLane`. Slice lanes implement it for `&[T]`; fixed lanes implement
it for `&[T; K]`. Their element references use the backing data lifetime rather than merely the temporary
borrow of the lane object, and a test verifies that fixed-lane references can escape the scope in which the
lane value was produced. That behavior is sound for immutable backing memory and important if lanes are
cheap handles into persistent storage.

The consumer experiment succeeded at its main goal. One generic function over `Lane: RefLane<Elem = T>` now
collects lane values in tests, and one generic lane-norm function consumes all five benchmark plans. The
post-construction consumer bound is small and ergonomic:

```text
I: Iterator<Item = Lane>
Lane: RefLane<Elem = T>
```

The fully plan-generic construction function is much noisier because it must name backing, borrow, plan, and
associated lane lifetimes. This suggests a useful split: plan selection and construction are advanced or
infrastructure-like operations, while ordinary consumption can be simple once a lane iterator exists.

Generic consumption did not regress the fixed-width fast path. `SliceFixedLanes::<3>` still measures in the
same approximately 4-microsecond range as raw `as_chunks::<3>()`. Monomorphization preserves the concrete
lane representation behind the generic `RefLane` bound. This is evidence that the Rust-style producer and
consumer trait meeting point can preserve specialization without requiring a single erased lane type.

Implementing `RefLane` directly for `&[T]` and `&[T; K]` exposed a Rust method-resolution hazard: inside
the trait implementation, an unqualified `self.get(index)` can resolve recursively to the trait method
instead of slice indexing/access. The implementation must fully qualify slice operations. The hazard is
especially easy to hit because arrays otherwise obtain slice methods through autoderef. Treat this as an
implementation lesson, not necessarily a fatal flaw in implementing lane capabilities for standard reference
types.

The experiment confirms that associated producer types are essential. The dynamic-width dense plan and the
fixed-width plan can expose concrete standard iterators, while the weaker plans expose custom persistent
views and cursors. One uniform iterator type would erase these differences before collection. A downstream
integration test can implement `RefLanes` for a local plan wrapping `PositionalLanes`, preserving the same
coherence escape hatch as element traversal, but the lifetime and associated-type boilerplate is substantial.

`SplitAxis` currently uses rank-preserving unit-axis decomposition for strided layouts. Splitting axis `a`
produces a lane-origin layout whose axis `a` length is one and a lane-body layout whose other axis lengths
are one, with both retaining the original strides. This avoids rank-changing type machinery for traversal
experiments. The experiment proves that the representation is mechanically workable, not that full `Layout`
is the right output bound. Lane origins and bodies may ultimately need a lighter offset-geometry interface,
especially once outer lane iteration order and higher-rank decompositions are designed. The names are also
still suspect: `factor_axis` better describes the operation than `split_axis`, and `Outer`/`Inner` may be
clearer than `Origins`/`Body`.

The storage experiment exposed an important capability distinction. Slice storage can provide an exact
contiguous run for any valid in-bounds position and length. Paged storage can sometimes provide contiguous
runs but may stop at page boundaries, so the same simple capability cannot honestly cover both. The design
likely needs separate levels such as guaranteed contiguous runs, maximum/partial run evidence, and cursors
that stitch fragmented runs together. Treating a page-crossing failure as end-of-lane-iteration would be
semantically wrong.

Open design questions now concentrate on the consumer ladder rather than producer existence:

- whether exact length, positional random access, and repeatable iteration are all mandatory baseline lane
  semantics, or whether iterable-only lanes should be weaker;
- how contiguous and fixed-width refinements should be named and exposed as consumer capabilities;
- whether lane iterators should implement standard exact-size/double-ended traits where possible;
- how backing lifetimes should be represented consistently for views, runs, decoded references, and future
  storage-specific reference types;
- whether `IndexSpace` or `Layout` should become explicitly rank-aware enough to express the semantic
  rank-one lane body and rank-(R - 1) outer lane-position factorization.

The first experiment is deliberately narrow. Positional, affine, and contiguous lane plans currently treat
empty lane bodies as logical empty lanes, but dense chunked representations cannot yet represent them
because zero-width chunking is invalid. The experiment does not define negative-pitch dense reversal,
higher-rank outer lane ordering, mutable lane disjointness, or automatic plan selection.


## Adaptive slice-strided run experiment

The first rank-`N` normalization/coalescing experiment now exists. `nd-layout` has `UnitStrideRuns<N>`,
which currently accepts nonzero positive-stride strided layouts, sorts non-singleton axes by memory stride,
coalesces adjacent axes when the next stride equals the prior axis length times stride, and yields maximal
contiguous memory runs. Negative strides and zero strides currently cause the adaptive element plan to fall
back rather than being normalized.

`StridedRunTraversal` in `nd-strided-layout` uses that evidence for any storage implementing the short-run capability. `nd-array` re-exports it under the older slice-oriented experiment name. It exposes
one concrete public iterator type whose hidden implementation is either a contiguous-run cursor or the
positional baseline. The run cursor forwards `fold` through whole backing slices. This is the first useful
test of a data-driven adaptive iterator rather than a family of unrelated concrete traversal types.

The element-iteration result is strong. In local 128 by 128 `u64` benchmarks, the adaptive run iterator is
approximately at the direct-slice ceiling for contiguous layouts, approximately 2.2 microseconds for
row-strided layouts with contiguous rows, and approximately 1.3 microseconds for reversed dense axes because
unspecified-order iteration permits memory-order traversal. Positional traversal remains around 32
microseconds in the same local snapshot. This supports the hypothesis that one adaptive concrete type can go
far for element iteration, where every representation yields the same item type.

Collection is different. `collect::<Vec<_>>()` through the custom adaptive iterator remains around 33
microseconds even when traversal is one contiguous run, while collecting a raw slice is around 2.6
microseconds. Exact `size_hint` is not enough: stable Rust does not expose the standard library's internal
trusted-length collection specialization to user-defined iterators. Fast `fold` does not imply fast
`collect`. Terminal built-ins, representation-preserving concrete iterators, or future standard-library
capabilities are separate design problems.

The lane half of the experiment is `SliceStridedLanes` in `nd-array`. It is rank-generic over `StridedLayout<N>` and
returns one public adaptive lane enum with contiguous slice lanes and positional fallback lanes. Its outer
lane-position iterator uses rank-`N` strided offsets rather than the rank-two pitch shortcut. It also detects
when unit-stride lanes are densely packed in logical outer-lane order and then uses `slice::ChunksExact` as
the outer producer. This detection is a lane-specific use of the same axis-coalescing algebra, currently
restricted to logical outer order rather than memory-reordered outer order.

The lane result is more nuanced than the element result. In the `3 × N` norm benchmark, adaptive dynamic
lanes reach the dynamic dense-lane performance of approximately 29 microseconds for fold-style consumption.
That is evidence for consumer inversion: when the outer adaptive iterator's `fold` constructs contiguous
variant values inside one matched branch, the compiler can propagate the representation through the consumer.
In pull-style `collect`, the same adaptive lanes cost approximately 54 microseconds versus approximately 30
microseconds for concrete dense lanes. The enum variant is no longer statically visible after crossing each
`next()` call, and the collection loop repeatedly rediscovers it. This is direct evidence that heterogeneous
lane representations are not merely an implementation detail when representation affects the item type.

The emerging boundary is therefore:

```text
element iteration:
  adaptive concrete iterators can cover much of slice × strided storage well

lane/subarray iteration:
  adaptive types are useful, but heterogeneous item representations preserve optimization
  most strongly when consumed through traits or representation-aware terminal operations

fixed small widths:
  const-generic evidence remains a separate ceiling and cannot be manufactured at runtime
```

The current adaptive lane implementation is experimental. It does not reorder outer lane positions by memory
stride, does not normalize negative lane interiors, does not yet use affine cursor state for non-contiguous
lanes, and does not resolve whether positional, affine, and contiguous rank-two plans remain independent
public plans or become internal representations/fallbacks.

## API direction implied by the experiments

Plans increasingly look like compilation machinery rather than user-facing vocabulary. A future facade type
for common slice-backed strided arrays can expose semantic operations while hiding plan selection and most
associated-type machinery. The richer storage/layout/plan library remains underneath for extension and
nonstandard representations.

The preferred semantic axis is two forms of traversal where order matters:

```text
unspecified order
logical order
```

Indexed iteration may not need to be a third ordering API if logical-order traversal can carry indices or
if index generation is treated as a separate adapter. That remains undecided.

`RefLane` is semantically a persistent finite rank-one sequence with exact length, random access, and
repeatable shared iteration. `Sequence` is currently the preferred eventual name over `Lane` for that
capability; no rename has been performed yet.

## Near-term experiments

1. Use blocked layouts as the second layout-side structural evidence family, reusing the shared run executor
   rather than writing another run cursor.
2. Extend run-oriented layout capabilities with negative-stride normalization, logical-order variants, and memory-ordered outer lane positions.
3. Build a generic positional lane baseline from axis decomposition before optimizing blocked lanes.
4. Decide how fold/unsigned-size/double-ended capabilities propagate through plan iterator wrappers.
5. Prototype mutable traversal only after the trusted-uniqueness and unchecked-access boundary is clear.
6. Defer automatic plan selection until layout-side and storage-side reuse have both been demonstrated.

## Non-goals for the next step

- automatic specialization-like dispatch;
- a mandatory parallel-plan dimension;
- copying ndarray's `NdProducer`/`Zip` hierarchy wholesale;
- treating windows as mutable merely because exact chunks are;
- designing all subarray producers before the element-plan evidence is stronger.
