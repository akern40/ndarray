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

The first vertical slice now exists. `nd-core` owns the position-run vocabulary and a storage-generic
`PositionRunIter` executor. `nd-strided-layout` owns `StridedRunTraversal`, which lowers strided layouts to
unit-stride position runs when possible and otherwise falls back to positional traversal. `nd-array` no
longer owns the run-stitching cursor; its former slice-specific run traversal is a re-export of the generic
strided plan.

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
