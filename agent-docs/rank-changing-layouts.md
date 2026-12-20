# Rank-Changing Layout Operations

Working note on rank-changing operations in `nd-layout` and their boundary with `nd-core`.

## Fixed-rank ceiling (`0..=12`, no bail-out to `Dyn`)

On stable Rust (without `generic_const_exprs`), `N ± 1` arithmetic cannot be written generically over `const N: usize`.

- **`Rank`, `ShapeN<N>`, `StridesN<N>`, and `StridedLayoutN<N>` stay uncapped**: do not put `Smaller` or `Larger` on `Rank` or `Layout`. Doing so forces fake boundary types (`0 - 1 = 0`, `max + 1 = Dyn`) and caps `Rank` itself at a macro ceiling.
- **±1 traits use a flat forwarding macro up to rank 12** (matching Rust std's 12-tuple limit):
  - `InsertAxis`: `StridedLayoutN<0..=11> -> StridedLayoutN<1..=12>`, plus `StridedLayoutDyn -> StridedLayoutDyn`.
  - `IndexAxis` and `MergeAxes`: `StridedLayoutN<1..=12> -> StridedLayoutN<0..=11>`, plus `StridedLayoutDyn -> StridedLayoutDyn`.
  - All logic lives in generic helper methods (`index_axis_into<const M: usize>`, etc.); the macro only forwards `(N, N - 1)` pairs.
- **No silent bail-out to `StridedLayoutDyn` at `N = 12`**:
  - Preserves semver compatibility if the ceiling grows or `generic_const_exprs` stabilizes.
  - Avoids a silent heap-allocation cliff and `Index: Sized` (`[usize; N]`) → `!Sized` (`[usize]`) mismatch.
  - Avoids a one-way ratchet (`12 -> insert -> Dyn -> remove -> Dyn`) and avoids `#[cfg(feature = "alloc")]` trait impls on `no_std` types.
  - Crossing between fixed and dynamic rank is always explicit via `into_dyn()` and `try_into_fixed::<const M: usize>()`.
- **Target-rank (`N -> M`) ops are uncapped**: `Broadcast` and zero-copy `Reshape` are parameterized by target shape/rank and work for arbitrary `<const N: usize, const M: usize>`.

## Rank-0 policy

- **Keep rank 0 valid in `nd-layout`** as the degenerate base case (`ShapeN<0>`, `StridedLayoutN<0>`, 1 element at offset 0). This avoids runtime/const guards against `0` and lets generic `L: IndexAxis` code (such as `sum_axis` / `map_axis`) work uniformly for ranks `1..=12` and `DynRank`.
- **Return scalars for 1D in high-level `nd-core` APIs**: user-facing 1D indexing/reductions return `T` / `&T` / `&mut T` directly rather than exposing 0-D arrays as a primary user concept.

## Primitives

- **`IndexAxis: Layout`**: `index_axis(self, axis: usize, index: usize) -> Option<(Self::Indexed, isize)>` — fixes one coordinate along `axis`, drops the axis, and returns the placement translation. Covers unit-axis removal at `index = 0`.
- **`InsertAxis: Layout`**: `insert_axis(self, axis: usize) -> Option<Self::Inserted>` — inserts a length-1, stride-0 axis at `0..=self.ndim()` with zero translation.
- **`MergeAxes: Layout`**: `merge_axes(self, take: usize, into: usize) -> Option<Self::Merged>` — fuses two compatible axes (`take != into`), reducing rank by 1 when `take` is inert or its stride matches `into`'s extent (`stride[take] == len[into] * stride[into]`, or empty/unit cases).
- **`Broadcast<S: Shape>: Layout`**: `broadcast_to(self, target: S) -> Option<Self::Broadcasted>` — right-aligned broadcasting to an explicit target (prepends stride-0 axes and expands length-1 axes with stride 0). Implementations are unsafe: each output offset must equal its projected input offset, relative to the same origin. This lets a read-only array view keep its cursor without validating the backing storage again.
- **`CoBroadcast<Rhs>`**: `co_broadcast(&self, other: &Rhs) -> Option<Self::Output>` computes a common target shape without applying it to any layout or array. If the output rank is not inferred, or a different rank is desired, use `co_broadcast_to::<T>` with `CoBroadcastTo`.
- **`Reshape<S: Shape>: Layout`**: `reshape(self, target: S) -> Option<Self::Reshaped>` — zero-copy strided reshape when existing axes coalesce cleanly into `target` without moving data.
- **Fixed↔Dyn conversions** (inherent on `StridedLayoutN<N>` / `StridedLayoutDyn`): `into_dyn(self) -> StridedLayoutDyn` (`alloc`) and `try_into_fixed<const M: usize>(self) -> Option<StridedLayoutN<M>>`.
