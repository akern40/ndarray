# Ratchet review

File-by-file design review of the `next` branch. A file listed as done has been reviewed by the human
and its current design is settled; changing it needs a new design discussion.

## nd-layout

| file | status | settled design |
|---|---|---|
| `order.rs` | done | `Order` is a plain two-variant enum: `RowMajor`, `ColMajor`. |
| `rank.rs` | done | `Rank` is a type-level marker (`ConstRank<N>`, `DynRank`) exposing `const N: Option<usize>`; `Ranked` gives a value its `NDim: Rank` and runtime `ndim()`, with a blanket impl for `&T`. |
