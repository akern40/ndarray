# Feature Flags and Crate Boundaries

Working note on avoiding Cargo feature-matrix sprawl on the `next` rewrite branch.

## Why legacy `ndarray` cannot test only `--all-features`

1. **Behavior-swapping features**: features like `blas` replace pure-Rust `matrixmultiply` paths inside `dot` / `general_mat_mul`, and `std` swaps out `#[cfg(not(feature = "std"))]` implementations. Testing only `--all-features` leaves the pure-Rust and `no_std` paths uncompiled and untested.
2. **External link dependencies**: `blas` links `cblas-sys`, which fails to link without a native C BLAS library or mock harness, so `--all-features` cannot run in a default environment.
3. **Feature-off compilation failures**: Cargo feature unification merges features across the entire dependency graph. Turning off `default` (`--no-default-features`) or combining a single feature without `std` (`--no-default-features --features approx`) exposes missing `alloc` imports and undeclared `std` dependencies that `--all-features` masks.

## Rules for `next`

- **Strictly additive features**: a feature may expose new types or impls, never swap out an implementation or change semantics of existing code.
- **Separate crates for backends and integrations**: put BLAS, Rayon, Serde, Approx, and similar optional integrations in separate crates rather than Cargo features on core crates.
- **Keep core crates to at most one feature axis (`alloc` / `std`)**: with at most one optional feature per crate, the full feature powerset is just `--no-default-features` and `--all-features` (or checked automatically via `cargo hack --feature-powerset`).
- **No feature-gated trait impls on `no_std` types**: never gate a trait impl for a `no_std` type (e.g. `StridedLayoutN<12>: InsertAxis<Inserted = StridedLayoutDyn>`) behind `#[cfg(feature = "alloc")]`, because Cargo feature unification can let a `no_std` downstream crate accidentally depend on it and then break under `--no-default-features`.
