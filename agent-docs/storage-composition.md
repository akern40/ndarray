# Storage and composition design

Current conclusions first. This file covers `nd-storage`, concrete storage implementations, and the
`nd-core` composition boundary.

## Separation of concerns

Layouts produce signed element displacements. Storage interprets those displacements in a position space.
`nd-layout` and `nd-storage` intentionally do not depend on each other.

The trait ladder is deliberately small:

```text
PositionSpace
  associated Position + checked displacement by signed element offsets

Storage: PositionSpace
  associated element type

RefAccess: Storage
  checked positional shared access

MutAccess: RefAccess
  checked positional mutable access

IntoElements: Storage
  consuming storage-order element iteration
```

`PositionSpace` is analogous to `IndexSpace`: logical indices form the space in which layouts operate,
while positions form the space in which storage operates. Position arithmetic and access validity are
storage concerns; logical geometry is a layout concern.

Composition validation is not part of `PositionSpace`. An earlier probe put layout-offset-bound validation
on storage and was reversed because it made storage responsible for a layout/storage invariant.

## Positions

Positions are opaque associated values. They need not be `usize`; a test-only paged representation showed
that displacement arithmetic can be representation-dependent even when a linear external position is also
possible.

Current concrete storages use linear `usize` positions:

- valid element positions are `0..len`;
- `len` is a boundary position: displacement may produce it, but access there fails;
- positions above `len` are outside the position space.

Open semantics:

- whether `displace` merely performs representable arithmetic or proves membership in a position space;
- whether element positions and boundary positions should be distinct types or concepts;
- what empty-array placement requires beyond displacement to a boundary.

## Access lifetimes are semantic information

Shared slice storage is special because `&'a [T]` is copyable and can produce backing-lifetime references:

```text
SliceStorage<'a, T>::get -> Option<&'a T>
```

Mutable or owned storage generally reborrows through `self`:

```text
VecStorage<T>::get         -> Option<&'_ T>
SliceStorageMut<'a, T>::get -> Option<&'_ T>
PagedStorage<T>::get       -> Option<&'_ T>
```

`MutAccess::get_mut` reborrows through `&mut self`. It cannot return backing-lifetime `&'a mut T` from
repeated borrowing calls without risking aliasing mutable references. Backing-lifetime mutable access must
come from consuming or uniquely decomposing a view/storage, not merely borrowing it.

Do not erase these distinctions prematurely behind a lowest-common-denominator trait. They affect consuming
iteration, view lifetimes, and user-visible API quality.

## Concrete storage evidence

### Borrowed slices

`SliceStorage` and `SliceStorageMut` are position-based resources. They expose lengths, checked positional
access, and checked contiguous ranges. They do not know layouts or logical origins.

Mutable borrowed slices are useful evidence about aliasing and ownership movement, but slices support too
many capabilities to discriminate the eventual access-trait boundary by themselves.

### `VecStorage`

Owned linear storage over `Vec<T>`:

- position space covers initialized length, not capacity;
- `len` remains a boundary position;
- consuming iteration is storage-order `vec::IntoIter`.

### `PagedStorage`

Owned storage split across page vectors:

- external positions are currently linear `usize` values;
- positional access divides by page length;
- contiguous range access stops at page boundaries;
- consuming iteration flattens pages in storage order.

Paged storage is important because it exposes the cost of canonical-position recomputation. A future
page-aware cursor may need page index plus offset or a cached page rather than repeated division and
remainder. This is a key test case for separating canonical positions from traversal cursors.

## `ArrayBase` composition

`ArrayBase<S, L>` stores:

```text
storage: S
layout: L
zero_position: S::Position
```

`zero_position` is the position corresponding to layout offset zero. Logical zero is not generally the
first storage position, especially with negative strides.

Composition is established by `try_compose`, currently requiring `S: RefAccess` even though the resulting
array may later support mutation. Validation is intentionally strong:

1. the product of nonzero axis lengths must fit the supported logical-size cap;
2. element-distance span must fit `isize`;
3. byte span must fit `isize` for the element type;
4. for every valid logical index, layout offset calculation, position displacement, and positional shared
   access must all succeed.

This means holes outside the layout image are acceptable, while holes inside it reject composition. The
scan is linear in logical size and therefore not a scalable final construction strategy, but it is the
correctness oracle against which cheaper validation should be compared.

Empty layouts have no positions in the layout image. Current validation still requires displacement by zero
to succeed, so `zero_position` must be a representable boundary position.

## Mutability and uniqueness

Mutable borrowed slice construction rejects nonempty layouts unless `Layout::is_unique` reports uniqueness.
Empty layouts are constructible because they access no positions.

Uniqueness is conservative. Construction requires provable uniqueness, so false negatives are acceptable;
false positives are not. Current strided and blocked implementations use superincreasing weighted-digit
analysis.

No unsafe mutable traversal exists yet. General non-contiguous mutable iteration will either need unsafe
reference construction that trusts layout bounds and uniqueness, or runtime checking/reordering. If unsafe
code trusts `is_unique`, that correctness query becomes memory-safety evidence and probably needs an
explicit trusted-layout contract rather than remaining merely a safe conservative query.

## Structural transformations at the composition boundary

`reverse_axes` transforms only layout metadata and preserves storage and zero position.

`invert_axis` transforms layout metadata, applies the returned signed translation to `zero_position` using
storage displacement, and preserves storage. It does not currently rescan every logical index. This relies
on correct `AxisOps` implementations preserving the accessible-position image up to translation. Because
access is still checked, incorrect implementations can cause logical failure but not memory unsafety. If
future unchecked access relies on preservation, transformation correctness must become part of a trusted
contract.

## Design constraints going forward

- Do not make storage depend on layout metadata.
- Do not make layout depend on storage positions or element types.
- Keep composition validation in `nd-core` or another composition layer, not in either lower crate.
- Treat concrete second and third storage families as evidence before generalizing capabilities.
- Prefer capability hooks that traversal plans can compose, rather than moving every fast path into
  storage or layout themselves.

## Open questions

1. What is the exact contract of `PositionSpace::displace`?
2. Should canonical positions and traversal cursors be distinct associated types?
3. How should boundary positions and empty placement be typed?
4. Which validation invariants can be proven once at construction without enumerating all indices?
5. Which traits or marker traits become unsafe when contiguous or mutable fast paths require unchecked
   access?
6. How should consuming iteration compose logical layout order or multiplicity with storage-order
   `IntoElements`?
