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

## Lending iterators

Subarray traversal often needs items that borrow from the iterator or cursor state. Ordinary Rust
`Iterator` cannot express that generally. Rust appears to be moving toward native lending-iterator
support, and this design should aim to support lending iteration rather than work around its absence in a
way that becomes permanent.

Do not force all subarray producers into owning or backing-lifetime view types merely to satisfy ordinary
`Iterator`. Preserve enough internal structure for lending item types, especially mutable disjoint lanes
and chunks.

## Near-term experiments

1. Implement a second optimized plan family for `PagedStorage × StridedLayout`. This should expose whether
   canonical positions and cursor positions need to diverge.
2. Explore run-oriented layout capabilities using row-strided contiguous inner rows.
3. Decide how fold/unsigned-size/double-ended capabilities propagate through plan iterator wrappers.
4. Prototype mutable traversal only after the trusted-uniqueness and unchecked-access boundary is clear.
5. Defer automatic plan selection until at least two nontrivial plan families exist.

## Non-goals for the next step

- automatic specialization-like dispatch;
- a mandatory parallel-plan dimension;
- copying ndarray's `NdProducer`/`Zip` hierarchy wholesale;
- treating windows as mutable merely because exact chunks are;
- designing all subarray producers before the element-plan evidence is stronger.
