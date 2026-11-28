# Layout design

Current conclusions first. This file covers `nd-layout`: ranks, shapes, index spaces, layouts, and
axis-local structural transformations.

## Vocabulary

| concept | current meaning | explicitly excluded |
|---|---|---|
| `Rank` | compile-time knowledge of axis count | shape values, indices, strides |
| `Ranked` | bridge from rank type to runtime `ndim()` | owning a second runtime rank source |
| `Shape` | read-only axis-length geometry | strides, direct per-axis mutation |
| `IndexSpace` | canonical logical indices, validity, logical enumeration | memory order, offsets, storage |
| `Layout` | total map from valid logical indices to signed element offsets | memory, elements, storage, allocation |
| offset | signed displacement in element units from layout offset zero | byte displacement, physical address |
| `AxisOps` | grouped structural transformations preserving storage identity | pointer manipulation, copying |

`DynRank` means rank unknown at compile time. It is not a second runtime source of truth; runtime rank
comes from shape metadata.

Shapes are read-only in the narrow sense that there is no public API for mutating individual axis lengths
in place. Whole-value replacement and controlled invariant-preserving transformations are acceptable.
By-value operations remain the baseline because they can change type.

## `IndexSpace`

`IndexSpace` currently provides:

- an associated shape type;
- an associated logical index type;
- `contains` validity;
- canonical logical index enumeration.

`RowMajorIndices` is canonical row-major logical enumeration. It is not memory order, storage order, or a
fusion schedule. Those require layout/storage information that `IndexSpace` deliberately does not have.

Logical index iteration uses Rust iterators rather than a manual first/next protocol. This matches the
lazy iterator-first end state and integrates with normal Rust adapters.

## `Layout`

The current layout surface is intentionally small:

- `offset(&index) -> Option<isize>` is the checked correctness oracle;
- `offset_unchecked(&index) -> isize` is a safe arithmetic fast path for indices already known valid;
- `offset_bounds() -> Option<(isize, isize)>` reports inclusive reachable offset bounds, with `None` for
  empty layouts;
- `is_unique()` conservatively reports whether distinct valid indices always map to distinct offsets;
- `forward_contiguous_len()` conservatively reports exact forward contiguity;
- `offsets()` enumerates logical offsets.

`offset_unchecked` is not an unsafe memory-access authority. It only skips logical-index validation in
layout arithmetic. Any future memory-access use that trusts layout correctness will need a deliberately
designed trusted contract.

### `forward_contiguous_len`

`Some(len)` means logical iteration produces exactly offsets `0..len` in order. The default is `None`.
Unit-length axes must not block contiguity because their strides are inert: coordinate zero is the only
valid coordinate. Empty layouts can report length zero and rank-zero layouts length one.

This query exists because contiguous backing memory is an important fast path, but it is not a complete
traversal capability model. It does not describe inner contiguous runs, page-sized runs, or negative-order
memory traversal.

## Current layout implementations

### `StridedLayout<N>`

Affine fixed-rank layout:

```text
offset(x) = sum(x_a * stride_a)
```

- shape and strides use semantic fixed-rank representations backed by arrays;
- strides are signed `isize` values directly;
- constructor precomputes checked offset bounds;
- logical offsets use `StridedOffsets`, a cursor that advances index and offset together;
- `StridedOffsets::fold` special-cases the innermost axis so fold-driven operations avoid full carry work
  per element;
- uniqueness uses a conservative superincreasing-stride test over effective axes;
- forward contiguity is exact for positive row-major affine contiguity, including unit-axis edge cases.

The superincreasing test is conservative, not exact. This is acceptable for mutation because construction
requires provable uniqueness, not a proof that non-unique layouts are impossible.

### `BlockedLayout<N>`

Restricted hierarchical positive probe:

```text
offset(x) = sum((x_a / block_len_a) * outer_stride_a
               + (x_a % block_len_a) * inner_stride_a)
```

Current restrictions and consequences:

- every nonzero axis length must divide evenly into complete blocks;
- divisibility is a representation invariant even if another axis makes the index space empty;
- complete-block geometry makes exact offset bounds easy;
- reversal and inversion are representation-closed for this restricted form;
- offset iteration is still generic logical-index-based and is not a performance design;
- `forward_contiguous_len` remains conservative even though some blocked layouts contain contiguous tiles.

This is evidence that a non-strided layout can implement the same layout and axis-operation traits without
storage changes. It is not evidence that the final blocked representation is closed under slicing,
windowing, or the broader structural algebra. Partial blocks will require richer metadata.

## Structural transformations and `AxisOps`

A structural transformation preserves backing-storage identity, inspects no elements, copies or allocates
no storage, and changes only index-space/layout/placement metadata. If a concrete layout cannot represent
the result, the operation should report that fact or require explicit materialization; it must not hide a
copy behind a nominally zero-copy operation.

Current `AxisOps` is a grouped, closed trait with per-operation associated output types:

- `reverse_axes(self) -> Self::Reversed` is infallible for current implementations;
- `invert_axis(self, axis) -> Option<(Self::Inverted, isize)>` is fallible because signed arithmetic or a
  concrete representation may be unable to represent the result;
- `axis(index)` is the validated fluent selector boundary.

The semantic equation is:

```text
translation + output.offset(x') = input.offset(phi(x'))
```

where `phi` is the logical reindexing map. Translation is placement normalization, not part of the
mathematical permutation or inversion itself. For strided reversal the translation is zero because logical
zero is fixed. For inversion it is generally nonzero.

Composition of transformations must not drop placement translations. A transformation-envelope experiment
existed and was removed because it was bookkeeping glue rather than a useful layout representation, but
the algebraic requirement remains.

Axis values themselves are plain `usize`. A previous public rank-carrying axis token was removed because it
did not prove validity for a particular target. Reintroduce validated axis evidence only if a future
consumer can reuse that evidence across operations.

## Settled negative lessons

- Do not port old `Dimension`; it mixed rank, shape, index, strides, mutation, construction, iteration,
  and arithmetic.
- Do not use one single strided `Layout` trait; stridedness is a capability of some layouts, not the
  definition of layout.
- Do not use one rank-changing GAT for all transformation outputs; per-operation associated types compose
  better.
- Do not centralize unrelated transformations in a closed enum unless the enum represents a true primitive
  algebra. The removed `AxisTransform` enum bought neither expressivity nor speed.
- Spike `ExtStrided` remains useful evidence that rank, axis lengths, stride values, and axis-order
  guarantees are independent static/dynamic axes, but it is not implementation input.
- Axis-order guarantees must be constructor-enforced before they can be trusted as type-level facts.

## Open questions

1. What run/cursor capabilities should layouts expose beyond whole-layout forward contiguity?
2. Should reversal and inversion have symmetric fallibility, or is reversal truly baseline capability?
3. How should rank-changing operations be represented now that rank-preserving operations are grouped?
4. Can rank-preserving transformations normalize into bounded per-axis metadata, supporting representation
   closure and eventual `no_alloc` composition?
5. What negative-example layout should test operations that cannot remain representation-closed?
6. Should empty or unit-axis inversion transform inert metadata even when no observable positions change?
