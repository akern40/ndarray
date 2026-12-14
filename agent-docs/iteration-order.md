# Iteration order: settled design decisions

Decision record from the 2025-12 design discussion. Temporary working notes, not authoritative
documentation; the human-facing version belongs in the docs site.

## Decisions

1. **Logical order is row-major lexicographic (last axis fastest), always.** Memory order never
   participates in the definition of logical order. Column-major is purely a fact about strides.
2. **Ordered is the bare default everywhere order is observable.** No method may iterate unordered
   unless its name says so (`*_unordered`). For now, `_unordered` variants are mostly not provided
   at all.
3. **Unordered iteration is metadata-deterministic.** For a given build on a given machine, the
   order is a pure function of the layout metadata of the operation's operands (inputs *and*
   outputs). It must never depend on pointer values (alignment), thread scheduling, or environmental
   entropy (`HashMap` iteration order, RNG, timestamps). There is no guarantee across machines.
4. **Reductions guarantee deterministic grouping** under the same rules, because floating-point
   addition is non-associative and grouping determines result bits. Parallel reductions must use
   statically pre-chunked decomposition (a fixed function of metadata); parallelism may choose *who
   executes* a chunk but never the shape of the combination tree.
5. **`Order` parameters, if they ever exist, live only on sequence-producing leaf APIs** (flatten,
   serialization, interop export). Never in the layout type, never in the layout value. `Order`
   decides how a contiguous layout's strides are computed and nothing else.

## Reasoning

- Users arrive with a universal, invisible expectation that iteration is ordered: in Rust std,
  memory order and logical order are the same thing in 1D, so "ordered" is simply what iteration
  means. Nobody reads docs for a method called `fold`. Violating that expectation under a bare name
  produces deterministic wrongness — reproducible, stable, silent — the worst failure mode.
- Ordered-by-default can only ever cost speed, and only on memory that fights logical order
  (transposed views, foreign column-major data). Library-produced arrays are row-major contiguous,
  and ordered traversal of those coalesces to one contiguous vectorizable run: for owned data, the
  ordered path *is* the fast path. Slow is profilable; wrong is invisible.
- Closures can always observe order through side effects, so "order-invisible" is never a property
  of what users can do — only of whether the operation's *output* depends on order. Elementwise
  writes into disjoint outputs are the one case where output is truly order-invariant.
- Logical equality implying bitwise-identical reduction results is a property NumPy and master
  ndarray do not have; canonical-order reductions provide it because enumeration is a pure function
  of the index space.
- A canonical order is not needed as a correctness invariant internally: lockstep traversal (zip's
  fallback) requires only *agreement* among producers, and any consistently-chosen order satisfies
  it. Row-major is a commitment of the user-facing semantics, not of the machinery.

## Consequences for implementation

- `ArrayRef::reduce` and `ArrayRef::fold` were byte-for-byte identical except that `reduce` used
  unordered runs; both are ordered now.
- `Zip::fold`/`for_each` enumerate the shared index space in canonical order: the inner axis is the
  highest-index nontrivial axis, outer axes ascend, and coalescing may only merge logically adjacent
  axes (sequence-preserving), never stride-vote reordering.
- `Layout::offsets()`/`into_offsets()` are canonically ordered; zip's fallback path depends on this
  for pairing correctness. The contract is real but currently undocumented in rustdoc (documentation
  is human-written).
- Open: whether `for_each` gets a documented exception (disjoint writes make array output
  order-invariant) or follows the uniform rule. Currently it follows the uniform rule.
- Parked for the lazy-evaluation future: sequence collection could traverse unordered while writing
  elements to canonical positions indexed placement, making ordered output cheap even on hostile
  memory.

## 2026-12 revision: explicit order parameter everywhere (supersedes decisions 1, 2, 5)

The decisions above were revised twice. First (see `api-strata.md`): within the inner crates
(codename weft), there is no default at all — traversal order is chosen explicitly via
`iter_ord`/`iter_unord` engines. Then, the current state:

- **`iter_ord` always takes an order argument**: `arr.iter_ord(Order::RowMajor)`. There is no
  canonical order anywhere in the API — "ordered" means "in the order you passed," never "in the
  one true order." `Order` is binary at the API surface (`RowMajor`/`ColMajor`), runtime-valued.
- **The machinery underneath is arbitrary-permutation** by absorption, not by parameterization:
  enumerating layout `L` in permutation `P` is canonical enumeration of `L.permute_axes(P)`.
  Implementors realize col-major by reversing their shape/stride representation at entry and
  reusing the row-major code path. Zip reverses its axis storage before planning. No permutation
  buffers are needed anywhere, which sidesteps the dyn-rank/no-alloc storage problem.
- **Canonical row-major survives only inside the machinery** as the reference enumeration the
  layout algebra is defined around (`offsets`, `fold_ordered_runs` after absorption). It is never
  exposed at the API except as the explicitly-requested `Order::RowMajor`.
- **`IntoIterator` for arrays is deleted.** `for x in &arr` cannot take an argument, therefore
  cannot pick an order, therefore cannot exist inside weft. Facade crates may restore it.
- **`collect_ord(order)` is sequence-order semantics**: output is a flat `Vec`, so the sequence
  *is* the output and the order parameter says what sequence you get. (The rayon-style positional
  scatter trick does not apply to flat sequence output; it may matter later for lazy
  materialization into arrays.)
- **Tile/window iterators** keep canonical positional (row-major) enumeration for direct
  iteration — subview sequences are positional, and that meaning is unambiguous — but as zip
  producers they honor the zip's requested order via `into_iter_in(order)`.
- **Order-aware contiguous detection**: the single-contiguous-run fast path is only valid when
  memory contiguity matches the requested order. A row-major-contiguous array enumerated col-major
  must not collapse to one memory-ordered run; contiguity is now computed per requested order.

Implementation notes:
- `Layout::offsets(order)`, `into_offsets(order)`, `fold_ordered_runs(order, ...)`,
  `AffinePlan::normalize_ordered(order, ...)`, `AffineTraversal::ordered_plan(order)`.
- `IndicesIter` carries an `Order` and scans its odometer in the matching direction;
  `indexed_iter(order)` pairs order-matched indices (a mismatch bug was caught here during
  implementation: elements in one order, indices in another).
- Known performance gaps, deliberate for now: col-major `IndicesIter::fold` falls back to
  next-driven iteration; `StridedOffsetsDyn` allocates reversed copies for col-major pull
  iteration; pull iteration is the slow path by design regardless.

## Amendment: explicit order all the way down

The two positional exceptions are eliminated. `IntoIterator` no longer exists for `Indices`,
`Tiles`, or `TilesMut`; coordinate spaces and subview grids expose observable sequence order, so
they follow the same rule as everything else. Coordinate iteration is `iter_in(order)` (the
`IterInOrder` trait); tile iteration is `into_iter_in(order)`. Single-axis iterators (`AxisIter`,
`AxisChunksIter`) keep no order parameter because row-major and col-major coincide in one
dimension — order is degenerate there, not implicit.
