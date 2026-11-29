# Access-structure experiment

This note records the working contracts for the first producer-side composition experiment. It is temporary design scaffolding rather than authoritative documentation.

## Goal

Layout implementations should expose position-space access structure without knowing storage implementations. Storage implementations should expose position-space access capabilities without knowing layout implementations. Shared executors should compose the two sides.

The first proof target is unordered shared element traversal over strided layouts using both slice storage and paged storage through one run executor.

## Position runs

A position run is layout-side structural evidence consisting of:

- a starting displacement relative to the array zero position;
- a number of consecutive unit-displaced positions.

A run describes positions, not logical indices. The ordering of a run stream is part of the traversal contract. Unordered shared element traversal may use memory-order run streams; logical-order traversal generally cannot reorder them.

## Short-run capability

The experimental storage contract is short-run access. Given a valid position and requested length, storage returns the longest available contiguous run starting at that position, up to the requested length. Fragmented storage therefore does not need to expose a separate boundary query for the first executor prototype.

A short run may be empty only when the requested length is zero or no elements remain at a valid boundary position. Executors cannot make progress from an empty response to a nonzero request, so that response is outside the contract for valid nonempty traversals.

Runs are iterable and their items use the same reference representation as point access. This lets a shared executor consume a run without converting through a separate element reference type.

## Internal and external iteration

The executor still implements `Iterator`, but its `fold` implementation is structurally important. Pull iteration exposes one element at a time through `next`; push/internal iteration can consume each contiguous storage run inside one scoped dispatch. Both should produce the same item type, but internal iteration is expected to be faster for fragmented or guarded storage.

## Success criteria

The experiment succeeds if:

- slice-backed strided traversal keeps approximately its current fold performance;
- paged-backed strided traversal uses the same executor without paged-specific strided code;
- pull iteration and fold produce identical element sequences;
- short-run fragmentation is exercised by page boundaries;
- slice-specific pair code shrinks rather than merely moving customization elsewhere.

Exact-run lane construction is not part of this first contract decision. Lane users of short runs must check that the returned length is the requested lane length.

## First implementation result

The first vertical slice initially put the position-run vocabulary and a storage-generic
`PositionRunIter` executor in `nd-core`. `nd-strided-layout` owned `StridedRunTraversal`, which lowered
strided layouts to unit-stride position runs when possible and otherwise fell back to positional traversal.
`nd-array` no longer owned the run-stitching cursor; its former slice-specific run traversal became a
re-export of the generic strided plan. The ownership and trait shape in that paragraph were interim and are
superseded by the generic run-evidence result below.

`RefRunAccess` currently uses the short-run contract. Its associated run type must both dereference to a
slice and be iterable with the same reference representation as point access. That second constraint is what
allows the shared executor to consume runs without a conversion layer. Shared slice storage can keep runs
tied to the backing-data lifetime; mutable slice storage, vector storage, and paged storage use runs tied to
the storage borrow.

Paged storage now implements run access by truncating requested runs at page boundaries. Strided traversal
over paged storage required no paged-specific code in the strided crate and no strided-specific code in the
paged crate.

Representative local medians for a contiguous 128 by 128 `u64` array with page length 97:

| measurement | median |
|---|---:|
| paged positional fold/sum | ~34.7 µs |
| paged shared run traversal fold/sum | **~2.58 µs** |
| paged shared run traversal manual `next` sum | ~34.0 µs |
| paged shared run traversal collect | ~36.3 µs |
| slice-backed shared run traversal contiguous fold/sum | ~1.34 µs |
| slice-backed shared run traversal row-strided fold/sum | ~2.42 µs |

The slice-backed numbers are approximately unchanged from the custom slice cursor. This is the important
negative-control result: generalizing the executor did not materially regress the original slice×strided
fast path.

The paged pull/fold split is direct evidence for the internal-versus-external iteration distinction. The
same iterator type is fast under `fold`, where representation selection happens once and whole short runs
are consumed internally, but slow under repeated `next`, where every element crosses the custom iterator
state-machine boundary. This is not proof that external iteration must always be slow; it is evidence that
efficient composition cannot rely on external iteration as the only fast-path protocol.

## Contract comparison snapshot

A direct storage-level microbenchmark compared short-run access with a measured exact-run pattern using a
separate contiguous-length query followed by exact slice access:

| page length | measured exact pattern | short-run pattern |
|---:|---:|---:|
| 7 | ~11.7-12.5 µs | ~12.6-13.1 µs |
| 17 | ~6.25-6.67 µs | ~6.29-6.71 µs |
| 97 | ~2.15-2.29 µs | ~2.12-2.14 µs in the quieter run |

The differences are small enough that this experiment does not justify choosing either contract for
per-fragment performance reasons. The short-run contract instead remains attractive because it is a single
capability that carries fragmentation information implicitly and gives the executor enough information to
make progress. Its main cost is semantic: exact-length consumers such as contiguous lanes must check the
returned length rather than assuming success means exact length.

The full shared executor is slower than the direct storage-level loop (~2.58 µs versus ~2.1 µs at page
length 97), but remains more than ten times faster than positional traversal. The next optimization question
is executor overhead, not whether storage/layout composition is fundamentally blocked.

## Generic run-evidence implementation result

The second vertical slice generalizes the first experiment across layout families. `ContiguousRun`,
`UnitStrideRuns`, and the `UnorderedRuns` evidence trait now live in `nd-layout`. `UnitStrideRuns` is no
longer strided-layout machinery; it is a generic coalescer for independent affine Cartesian axes. A strided
layout uses its axes directly. A blocked layout instead decomposes each logical axis into inner and outer virtual axes and then
reuses the same coalescer. `UnitStrideRuns` now has a small fan-in dimension: strided layouts use one
virtual axis per source axis, while blocked layouts use two. The fan-in axes are stored in nested arrays
such as `[[RunAxis; 2]; N]`, avoiding both allocation and unavailable const-generic arithmetic like
`2 * N`.

`nd-core` now owns the generic `RunTraversal` plan. It works for any layout implementing `UnorderedRuns`
and any storage implementing `RefRunAccess`, choosing `PositionRunIter` when evidence is available and
positional traversal otherwise. `StridedRunTraversal` and the slice-specific compatibility layers have been
removed rather than kept as separate implementations.

Correctness tests cover blocked layouts over both slice and paged storage, including rank-zero, rank-two,
and rank-three blocked layouts. In particular, paged traversal stitches the blocked layout's contiguous
memory-order evidence across page boundaries without either implementation crate knowing about the other.

Representative local medians for the 128 by 128 `u64` traversal benchmark:

| measurement | median |
|---|---:|
| blocked positional fold/sum | ~77.8 µs |
| blocked shared run traversal fold/sum | **~1.28-1.34 µs** |
| contiguous strided shared run traversal fold/sum | ~1.25-1.28 µs |
| reversed-axes unordered shared run traversal fold/sum | ~1.25-1.27 µs |
| row-strided shared run traversal fold/sum | ~2.29-2.40 µs |
| paged contiguous shared run traversal fold/sum | ~2.67-2.87 µs |

The benchmark blocked layout is a complete tiling of contiguous memory. Once its virtual axes are sorted and
coalesced, the evidence collapses to one contiguous run of 16,384 elements. That explains why it reaches the
same performance tier as contiguous slice iteration. This is still architecturally significant: the blocked
layout did not require a bespoke cursor or pair-specific executor.

The experiment therefore now provides initial evidence in both composition directions:

- one layout family composing with multiple storage implementations;
- multiple layout families composing through one storage-generic executor.

Important limitations remain:

- `UnorderedRuns` is unordered occurrence evidence only; it does not solve logical-order traversal.
- complete-block blocked layouts still produce uniform run lengths after coalescing, so variable-length
  layout evidence remains untested;
- layouts without a positive unit-stride interior fall back to positional traversal rather than emitting
  useless length-one runs;
- affine non-unit sequences remain a separate structural family and are not represented by this contract.
