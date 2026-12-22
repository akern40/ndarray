# Layout safety model

Current conclusions first. This file covers what unsafe code may rely on when it turns a layout into
memory access. It supersedes the trust-boundary items in `design-overview.md`.

## Who is trusted for what

| fact | carried by | established by |
|---|---|---|
| a layout describes itself truthfully | `unsafe trait Layout` | the implementation |
| a layout or plan fits at an origin | `InBounds<P, T>` | its constructors |
| a child fits inside its parent | nothing; consumed on the spot | the extent check in `InBounds::try_map` |
| no other live view reaches these elements | `Exclusive` in `nd-core` | `&mut` storage, ownership, or an `unsafe` split |

Transformation and plan traits (`SliceAxis`, `SplitAt`, `Lanes`, `Traverse` and the rest) are safe. A
wrong implementation gives `None` or wrong elements on a shared view. It cannot reach outside storage.

## Why `Layout` still promises something about transformations

An extent is an interval, but an exclusive view owns a set of offsets. Split a matrix by columns and the
halves interleave:

```text
left:  0 . 2 . 4 .      extent 0..=4
right: . 1 . 3 . 5      extent 0..=4, placed at 1
```

A transformation of `left` that reaches offset 1 passes the extent check and aliases `right`. No cheap
check catches this, so mutable access relies on the `Layout` implementation: everything it produces stays
within its own offset set, and split parts, axis-indexed children and non-window tiles do not overlap.
Shared access never relies on this.

A promise by the layout's author covers only implementations the author wrote. For that reason no
transformation, traversal or plan trait takes a type parameter: `SliceAxis<MyRange>` would let a third
party implement it for someone else's layout. `SliceAxis` takes `AxisRange` instead.

## `Extent`

`Extent { min, max }` is inclusive. `None` means empty. A non-empty layout's extent contains offset 0,
which keeps the origin itself inside storage. A plan's extent need not contain 0.

## `InBounds`

`try_map` runs a closure on the inner value, takes back `(child, translation)`, and then checks that:

1. the child's extent, shifted by the translation, lies inside the parent's extent;
2. a non-zero translation is itself inside the parent's extent, because the origin moves there.

An empty child passes and keeps the parent's origin. `InBounds` says nothing about exclusivity.

Lanes, windows and chunks become a `TilePlan`, whose extent is the outer extent plus the inner extent.
Minting a tile still compares the tile's offset with the outer extent, because iteration offsets come from
`Traverse`, which is safe to implement wrongly.

`P` is generic through `Translate`, so `nd-layout` never names a cursor. `nd-core` adapts cursors with its
private `Placed<C>`; a separate base crate would have carried one trait with one method.

## `Exclusive` and `Shared`

`nd-core/src/placed.rs` holds both. All narrowing of an exclusive view goes through `Exclusive::rewrap`,
which is private to that module. `Exclusive` itself is private to the crate, because its closures could
otherwise be handed something other than a `Layout` transformation.

## Storage positions

Every cursor storage has positions `0..len`, and all of them can be read. Sparse-like storage returns its
implicit value at absent positions. This makes the extent check at the root sufficient for every storage;
there is no per-element scan.

## What `unsafe` is left in `nd-core`

- Root construction and `RawArrayParts`: the storage outlives the parts.
- Splits, tiles and chunks of exclusive views: the parts do not overlap.
- Element reads: `advance` followed by `read` or `fold_run`, with offsets from the array's own layout or
  from a plan already checked against its extent. This is still a bounds obligation, discharged next to
  the check rather than carried by a type.
- `from_raw_parts`: kept for `nd-zip`, whose producers advance several cursors in lockstep.
