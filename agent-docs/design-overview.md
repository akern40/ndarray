# Current design overview

`next` is a ground-up ndarray rewrite as layered crates. It is not a port of `master` or of the spike
branches. Build one abstraction at a time and treat spike code as evidence, not as implementation input.

## Non-negotiable constraints

- Stable Rust (pinned to 1.100), edition 2024.
- No panics in safe APIs. Fallible operations report invalid input with `Option` or `Result`.
- Safe public APIs with narrowly scoped, demand-driven internal `unsafe` proven with Kani.
- `nd-layout` maps logical indices to signed element offsets and never mentions memory, elements,
  allocation, or storage.
- `nd-storage` and `nd-layout` are independent siblings. Neither depends on the other.
- `nd-core` has no runtime dependency on `nd-strided` (or other concrete layout crates).
- No implicit broadcasting. Broadcasting is explicit.
- Bare Rust arrays, slices, `Vec`, and `Box` do not implement `Ranked`, `Shape`, or `Strides`. Use
  explicit wrappers (`ShapeN`, `ShapeDyn`, `StridesN`, `StridesDyn`) and conversions at boundaries.
- Feature flags are strictly additive; never swap implementations or change semantics behind a feature
  flag (see `feature-flags.md`).
- No sealed traits; extension points are `unsafe trait`s only when justified by concrete code and proofs.
- Device memory (GPU/accelerator) is out of scope. Memmap is treated as flat virtual memory; paging is
  a lower-priority outer-loop concern.

## Crate organization and dependencies

```text
nd-layout (no_std; optional `alloc` feature)
    ├── nd-strided (no_std; optional `alloc` -> `nd-layout/alloc`)
    │
    └──────────────┐
                   v
                nd-core (no_std + alloc)
                   ^
    ┌──────────────┘
nd-storage (no_std)

Specialized kernel / integration crates (future: nd-bits, nd-blas, nd-rayon, nd-serde, ...)
    depend on nd-core / nd-layout / nd-storage / nd-strided as needed
```

- **`nd-layout`** (`#![no_std]`, optional `alloc`): `Rank`, `ConstRank<N>`, `DynRank`, `Ranked`,
  `AxisValuesN` / `AxisValuesDyn`, `Shape`, `ShapeN` / `ShapeDyn`, `IndexSpace`, `Order`, `Layout`,
  rank-preserving and rank-changing layout/shape transforms, and `AffineTraversal` (`AffinePlan`,
  `AffineAxis`, `AffinePlanOffsets`).
- **`nd-strided`** (`#![no_std]`, optional `alloc` forwarding `nd-layout/alloc`): `Strides`,
  `StridesN` / `StridesDyn`, `Strided`, `StridedLayout<Sh, St>` (`StridedLayoutN`, `StridedLayoutDyn`),
  and `AffineTraversal` implemented for `StridedLayout`.
- **`nd-storage`** (`#![no_std]`): `Storage`, `RefAccess`, `MutAccess`, `IntoElements`,
  `ContiguousMemory` (`&[T]`, `&mut [T]`, `Vec<T>`), and later `RawCursor` / `RunCursor`,
  `OwnedStorage<T>`, and `BitStorage` / `BitCursor`.
- **`nd-core`** (`#![no_std]` + `alloc`): `ArrayBase<S, L>`, `OffsetIter`, capability-gated traversal
  (`for_each`, `reduce`, `fold`, `map`, `collect`), and later `Zip`, lanes, and `ArrayRef`. Depends only
  on `nd-layout` and `nd-storage` at runtime (`nd-strided` is a dev-dependency for tests/benchmarks).
- **Specialized crates**: bit-packed kernels (`nd-bits`), BLAS (`nd-blas`), parallelism, serialization,
  etc. live in separate crates as ordinary functions or extension traits rather than behind Cargo
  features on core crates or a central plan-dispatch registry.

## Feature flags

See `feature-flags.md` for full rationale. Summary of active rules:

- **Strictly additive**: enabling a feature may expose additional types or impls, never swap
  implementations or alter semantics of existing code.
- **Separate crates for backends/integrations**: optional backends (BLAS, Rayon, Serde, Approx, etc.)
  belong in separate crates, not Cargo features on core crates.
- **Minimal feature axes on core crates**: keep core crates to at most one optional feature axis
  (`alloc` / `std`).
- **No feature-gated trait impls on `no_std` types**: never gate a trait impl for a `no_std` type
  behind `#[cfg(feature = "alloc")]`, so downstream `no_std` crates cannot break under
  `--no-default-features` due to Cargo feature unification.

## Cursors and traversal

- **Capability-based layout evidence**: layouts expose normalized innermost-first `(len, stride)` loop
  nests via `AffineTraversal` (`ordered_plan` preserves logical order; `unordered_plan` flips negative
  strides, sorts by `|stride|`, and coalesces for memory locality).
- **High-level traversal semantics**: methods on `ArrayBase` choose defaults by semantics rather than
  exposing `iter_with(plan)` tokens — `for_each` and `reduce` default to memory order (unordered), while
  `iter`, `fold`, and `collect` preserve logical order.
- **Custom `collect`**: materialization uses an array-native `collect` (writing directly into
  `Vec::spare_capacity_mut()` via `MaybeUninit`) rather than `*_to_vec` helpers or relying on unstable
  `TrustedLen`.
- **Cursors**: flat-memory storages (`&[T]`, `&mut [T]`, owned buffers, memmap) use pointer/slice fast
  paths (`slice::from_raw_parts` for unit inner stride, `ptr.offset` otherwise). Non-flat and bit-packed
  storages will share a `RawCursor` / `RunCursor` abstraction (`PtrCursor` and `BitCursor`), with
  word-level bit kernels in `nd-bits` and paging handled as an outer-loop concern.

## Ownership and `Deref` (`ArrayRef`)

- **Current state**: `ArrayBase<S, L>` owns `S` directly and validates against `S::as_slice()`.
  Storage-erased views work via `.view()` (not `Deref`).
- **Target representation**: embed `(cursor, layout)` as a `#[repr(C)]` prefix in `ArrayBase` so common
  arrays can `Deref<Target = ArrayRef<C, L>>` (with `ArrayRef<PtrCursor<T>, L>` aliased as
  `ArrayRef<T, L>`, while still generalizing to `BitCursor`). This erases `S` across owned, borrowed,
  `Arc`, and memmap arrays with fewer generics.
- **Move provenance constraint**: a raw pointer cursor cannot safely sit beside a movable `Vec<T>`
  (moving `Vec<T>` retags its internal `Unique<T>`, invalidating sibling pointers under Stacked Borrows
  / Miri) or inline `[T; N]` (moving changes the stack address). Owned heap arrays under `ArrayRef` will
  therefore use a raw-pointer `OwnedStorage<T>` (like `ndarray`'s `OwnedRepr<T>`) that owns the
  allocation for `Drop` while the prefix holds the active cursor.
- Because `ArrayRef` does not carry the full backing slice length, removing per-call plan validation
  depends on establishing the construction-time layout trust boundary.

## Use of `unsafe` and Kani

- **Bottom-up, demand-driven**: start from concrete stdlib `unsafe` calls (`ptr.add`, `ptr.offset`,
  `&*ptr`, `slice::from_raw_parts`, `Vec::set_len`) with zero `unsafe trait`s, validating `AffinePlan`
  bounds directly against `slice.len()` on each call.
- **Minimal `unsafe trait`s**: extract `unsafe trait`s (`RawCursor` / `RunCursor`, and later the layout
  trust boundary) only after concrete implementations establish the exact minimal invariants actually
  needed (e.g. `offset_bounds` / `AffineTraversal` for reads; `is_unique` for `&mut` traversal).
- **Verification**: every `unsafe` soundness boundary gets Kani proof harnesses (`#[kani::proof]`),
  paired with Hegel property tests (`#[hegel::test]`) and divan/CodSpeed benchmarks.
- **Checks on `unsafe` contracts are debug-only**: a mistaken `unsafe impl` may be caught by debug
  checks (`debug_assert!`, tests, Kani), never by checks that run in production builds. Release code
  relies on the contract.

## Implementation roadmap (after PR #15)

1. **Concrete pointer `Zip`** (`nd-core`): shared coalescing/reordering across `AffineTraversal` layouts
   on `ContiguousMemory`, with Hegel tests, Kani proofs, and benchmarks. Zero `unsafe trait`s.
2. **Concrete pointer lanes** (`nd-core`): `StridedLane`, unit-stride slice lanes, and fixed-width
   `lanes_fixed::<K>` on `ContiguousMemory`, with Hegel tests, Kani proofs, and benchmarks. Zero
   `unsafe trait`s.
3. **Extract `RawCursor` / `RunCursor` + `OwnedStorage<T>` + `BitStorage`** (`nd-storage`, `nd-core`,
   `nd-bits`): generalize storage out of steps 1–2 using concrete `PtrCursor` and `BitCursor`
   implementations, plus word-level bit kernels.
4. **Layout trust boundary and `ArrayRef`** (`nd-layout`, `nd-core`): introduce the minimal `unsafe`
   layout contract and `Deref<Target = ArrayRef<C, L>>`, removing per-call plan re-validation.

## Active open questions

1. **Inherent traversal bounds vs. generality**: inherent `fold` / `reduce` / `for_each` / `map` /
   `collect` on `impl<S: ContiguousMemory, L: AffineTraversal>` cannot have a second inherent impl for
   non-contiguous storages or non-affine layouts; should they generalize to a single cursor/traversal
   capability trait or rely on `iter()` + extension traits for other `(S, L)` pairs?
2. **Public collection surface**: whether `SliceWriter` should stay private while `FromArray` and `Map`
   remain public.
3. **Mutable pointer cursors and uniqueness**: exact layout uniqueness contract needed for `&mut`
   traversal and non-overlapping mutable lanes/windows.
4. **Lending iteration**: how subarray/window iterators should expose lending views once Rust lending
   iterator ergonomics stabilize.
