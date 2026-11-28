# Current design overview

`next` is a ground-up ndarray rewrite as layered crates. It is not a port of `master` or of the spike
branches. Build one abstraction at a time and treat spike code as evidence, not as implementation input.

## Non-negotiable constraints

- Stable Rust, edition 2024.
- No panics in safe APIs. Total APIs report invalid input with `Option` or `Result`.
- No unsafe code currently exists. Unsafe traits or operations are demand-driven: introduce them only at
  the first concrete boundary where memory safety must trust an invariant that cannot be checked.
- `nd-layout` is currently `no_std`, `no_alloc`, and unsafe-free. It maps logical indices to signed element
  offsets and never mentions memory, elements, allocation, or storage. Small-memory constraints are not a
  global design straitjacket: do not contort representations around them before the need is concrete.
- `nd-storage` and `nd-layout` are independent siblings. Neither depends on the other.
- No implicit broadcasting. Broadcasting, if added, is explicit.
- Lazy and iterator-first evaluation is the intended end state. Mapping produces a lazy producer rather
  than allocating or evaluating eagerly; materialization is explicit. Lazy producers belong above layout:
  they share index-space geometry but are not themselves offset-addressable layouts.
- Structural transformations are metadata/layout transformations. They do not inspect elements, copy or
  allocate storage, change storage identity, or synchronize devices. Operations requiring those effects
  are explicit materialization or adaptation operations.
- Raw Rust arrays and slices are not inherently ranked. Use semantic wrappers and inexpensive conversions
  at boundaries rather than trait implementations that give one raw container conflicting meanings.
- Performance matters from the start, but optimization is incremental. Prefer construction-time validation,
  explicit fast-path capabilities, cursor/run traversal, and demand-driven unchecked contracts over hidden
  complexity.

## Layering

```text
nd-layout     logical geometry: rank, shape, index spaces, layouts, axis transformations
nd-storage    position spaces, storage identity, shared/mutable/consuming access capabilities
nd-alloc      allocating storage implementations built on nd-storage
nd-core       composition of storage + layout + zero position into array-like values
```

Dependency direction is intentional:

```text
nd-layout  nd-storage
    \         /
     \       /
      nd-core

nd-alloc depends only on nd-storage; nd-core uses nd-alloc in tests and benchmarks.
```

`nd-core` owns backed-array composition invariants. Layouts do not know positions or elements. Storage
does not know logical indices or layouts.

## Central model

- `Shape` describes axis lengths.
- `IndexSpace` adds canonical logical indices, validity, and logical index enumeration.
- `Layout` adds a total map from valid logical indices to signed element offsets.
- `PositionSpace` interprets signed element offsets as movement in a storage-specific position space.
- `Storage` adds an element type.
- `RefAccess` and `MutAccess` add checked positional access.
- `ArrayBase<S, L>` composes storage `S`, layout `L`, and a `zero_position` denoting the storage position
  corresponding to layout offset zero.

The composition invariant is strong: for every valid logical index, the computed position must be valid
and dereferenceable. Current composition validation enumerates every logical index and checks the full
pipeline. This is deliberately conservative and semantically simple, even though it is linear-time.

For nonempty rectangular layouts, logical zero is valid, so `zero_position` denotes an element position.
For empty layouts it may denote a boundary position. Element positions and boundary positions are still
conceptually unresolved; current linear storages use `len` as a valid boundary for displacement but not
access.

## Current implementation snapshot

| area | current state |
|---|---|
| layouts | fixed-rank dynamic-extent `StridedLayout<N>` and restricted complete-block `BlockedLayout<N>` |
| axis operations | `reverse_axes` and `invert_axis` through grouped `AxisOps`; validated fluent axis selection |
| borrowed storage | shared and mutable slice storage |
| owned storage | `VecStorage` and `PagedStorage` |
| composition | generic `ArrayBase<S, L>` with strong construction validation |
| access | checked positional shared and mutable access; no unsafe access |
| shared iteration | unordered occurrence semantics; positional baseline plan |
| indexed iteration | positional indexed iterator using logical index enumeration |
| optimized traversal | explicit `SliceStridedTraversal` fast path for fully contiguous slice-backed strided layouts |

## Current major design decisions

### Shared element iteration is unordered

`.iter()` must yield exactly one occurrence per logical element, preserving multiplicity, but the order is
unspecified. Aliased logical indices produce repeated occurrences. Tests compare sorted multisets rather
than sequence order. This makes storage-order, blocked, vectorized, and parallel traversal semantically
substitutable.

The current positional implementation happens to follow layout offset enumeration, but that is not the
contract. Whether indexed iteration promises logical order is not yet settled.

### Traversal plans are the extension mechanism

Stable Rust cannot specialize overlapping implementations for storage/layout pairs. Instead, traversal
implementations are explicit plan types implementing a traversal trait for a pair. The default plan is
`PositionalTraversal`; users choose optimized plans with `iter_with(plan)`.

Plan types solve two coherence problems:

- multiple plans may apply to the same storage/layout pair without overlapping impls;
- downstream users can define a local plan type even when both storage and layout types are foreign.

Plans are consumed by value so future plans can carry runtime configuration or backend handles. The same
general pattern is expected later for matrix-multiplication backends.

Automatic plan selection is deliberately deferred. It raises unresolved questions about type identity,
layout transformations, replanning, priority, and validity conditions.

### Parallelism is not a required planning axis

Do not multiply the required implementation space by making parallelism a separate mandatory dimension
alongside layout and storage. Keep required planning focused on layout/storage composition. An optional
marker or capability for parallelizable plans may be considered later, but is not currently endorsed.

### Lending iteration matters

Subarray iteration will often need to yield views borrowing from the iterator state. Rust is moving
toward native lending-iterator support, and the design should not foreclose it. Non-overlapping mutable
subarray iteration is legitimate; overlapping windows cannot safely offer mutable iteration.

## Deferred or rejected directions

- implicit broadcasting
- wholesale porting of old `Dimension` or spike code
- typenum as the core rank representation
- a single rank-changing `WithRank` GAT
- compile-time extents as the first implementation slice
- automatic specialization-like traversal dispatch on stable Rust
- treating sparse formats as merely exotic storage; sparse position maps generally entangle layout and
  sparsity data

## Active open questions

1. Can layout and storage expose reusable cursor/run capabilities without coupling the crates?
2. Are canonical positions and traversal cursors distinct abstractions, especially for paged storage?
3. How should element positions, boundary positions, and empty-layout placement be represented?
4. Which layout invariants eventually become trusted unsafe contracts when unchecked mutable or contiguous
   access needs them?
5. How are subarray producers represented, and where do lending iterators fit?
6. How should multi-array lockstep traversal compose plans without recreating ndarray's scattered API?
7. Can useful automatic plan selection exist without making array types or transformations unpredictable?
