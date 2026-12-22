# Ratchet review

File-by-file design review of the `next` branch. A file listed as done has been reviewed by the human
and its current design is settled; changing it needs a new design discussion.

## nd-layout

| file | status | settled design |
|---|---|---|
| `order.rs` | done | `Order` is a plain two-variant enum: `RowMajor`, `ColMajor`. |
| `rank.rs` | done | `Rank` is a type-level marker (`ConstRank<N>`, `DynRank`) exposing `const N: Option<usize>`; `Ranked` gives a value its `NDim: Rank` and runtime `ndim()`, with a blanket impl for `&T`. |
| `shape/traits.rs` | done | `Shape` is read-only axis-length geometry with `ndim`/`axis_len`/`iter_lens` consistency and checked `size` (rank 0 has size 1). Rank-preserving resize/reorder operations return `Self`; rank-changing insert/remove use associated output types. |
| `shape/shape_n.rs` | done | Fixed-rank insert/remove use step impls through rank 12. Construction, destructuring, and fixed↔dynamic conversion stay concrete and explicit; there is no generic owned-shape or pattern-matching abstraction. |
| `shape/shape_dyn.rs` | done | Dynamic-rank construction and fixed↔dynamic conversion stay concrete and explicit; there is no generic owned-shape or pattern-matching abstraction. |

## Pending notes for later files

### nd-core

- Rank-0 arrays must not exist as a user concept. Rank 0 stays valid in `nd-layout` (identity of
  `co_broadcast`; base case for `IndexAxis`; a rank-0 layout broadcast to `t` repeats one element),
  but nothing stops `ArrayBase<S, StridedLayoutN<0>>` at the type level. When reviewing `nd-core`,
  make sure no constructor or method can produce a rank-0 array: indexing and reductions down to no
  axes return `T` / `&T` / `&mut T`, and scalar operands enter broadcasting through closures, not as
  0-d arrays.
