# Codemap

The public API of the workspace as it exists today, plus the unbuilt pieces in dashed form.
Legend: plain text exists; `[ ]` prefix marks unbuilt or undecided nodes (the "dashed lines").
Method lists are selective: constructors and structurally important methods, not every accessor.

## Layer 0: vocabulary — nd-layout

```
nd-layout
├── Order                            enum: RowMajor | ColMajor   (the only speakable orders)
│
├── Rank system
│   ├── Rank                         trait: Copy+Eq rank representation
│   ├── ConstRank<N> / DynRank       the two rank representations
│   └── Ranked                       trait: ndim() + NDim assoc type
│
├── Shape system
│   ├── Shape                        trait: per-axis lengths (iter_lens, axis_len, size...)
│   ├── ShapeN<N>  (= AxisValuesN<usize, N>)     fixed-rank shape
│   ├── ShapeDyn   (= AxisValuesDyn<usize>)      dynamic-rank shape
│   └── shape algebra traits: ResizeAxis, ReorderShape, RemoveShapeAxis, InsertShapeAxis, CoBroadcast, CoBroadcastTo
│
├── IndexSpace                       trait: shape() + contains(index); the read-only geometric interface
│   └── implemented by shapes themselves, layouts, and array types downstream
│
├── Layout                           unsafe trait — THE core abstraction: IndexSpace + position→offset mapping
│   ├── offset / offset_unchecked / offset_bounds / is_unique      (the mapping, pointwise)
│   ├── offsets(order) / into_offsets(order)                       (ordered pull enumeration)
│   ├── fold_ordered_runs(order, ...)                              (ordered internal iteration; default = pull fallback)
│   ├── fold_unordered_runs(...)                                   (REQUIRED: implementor-chosen memory-optimal)
│   └── axis_stride, forward_contiguous_len...
│
├── LaneLayout                       1-D layout (len, stride); order-degenerate
├── LanePlan                         outer AffinePlan + inner LaneLayout decomposition
│   └── [!] lane_plan: dead machinery, no consumers — delete or rewire into unordered traversal
│
├── AffinePlan                       a frozen traversal order in data form (order absorbed at construction)
│   ├── normalize_ordered(order, axes) / normalize_unordered(axes)
│   ├── offsets / into_offsets / fold_runs                         (no order params — frozen at construction)
│   └── AffineAxis                                                 (len, stride) pair
├── AffineTraversal                  unsafe trait: ordered_plan(order) / unordered_plan / lane_plan(axis)
│
├── axis algebra traits              (layout → layout transformations with translations)
│   ├── ReorderAxes, InvertAxis, SliceAxis, SplitAt, StepAxis, SplitAxis,
│   │   IndexAxis, InsertAxis, MergeAxes, Broadcast (broadcast_to), Reshape, SelectAxis
│   └── AxisSelection<T>             fluent single-axis chaining (.slice/.invert/.split/.index/.merge...)
│
├── Indices<Sh>                      coordinate space: shape + origin + end (position-valued, no memory)
│   ├── iter_in(order) via IterInOrder                               explicit-order coordinate enumeration
│   ├── split_at(axis, index)                                        region splitting for zip
│   └── IndicesIter                                                  pull iterator over positions
│
└── subview plan traits              (layout → decomposition into outer × inner layouts)
    ├── Lanes / ExactChunks / Windows / AxisChunks / AxisWindows     each: *_plan(axis/shape) -> TilePlan
    └── TilePlan, LanePlan, AxisChunkPlan                            decomposition descriptors
```

## Layer 0.5: memory — nd-storage

```
nd-storage
├── Storage                          trait: elements exist somewhere
├── IntoElements                     owned storage that can yield its elements
├── Cursor<T>                        trait: Copy pointer-like position in memory (read at displacement)
├── CursorMut                        write-capable cursor
├── CursorStorage / CursorStorageMut unsafe traits: bind storage to cursor types
├── StableStorage                    marker: base address stable across moves (required for Array)
└── PtrCursor<T>                     the raw pointer cursor (unsafe as_slice etc.)
```

## Layer 1: concrete layouts — nd-strided

```
nd-strided
├── Strides trait + StridesN<N> / StridesDyn        stride vectors (+ row_major/col_major/contiguous constructors)
├── StridedLayout<Sh, St>                            THE workhorse layout: shape + per-axis strides
│   ├── StridedLayoutN<N> / StridedLayoutDyn         type aliases
│   ├── row_major / col_major / contiguous(shape, order)   constructors
│   └── implements: Layout, AffineTraversal, all axis algebra, all subview plan traits
└── StridedOffsets / StridedOffsetsDyn / IntoStridedOffsetsDyn   pull iterators (order absorbed internally)
```

## Layer 2: arrays and traversal — nd-core

```
nd-core
├── ArrayRef<C, L>                   the core unsized-ish reference type (cursor + layout)
│   ├── iteration: iter_ord(order) / iter_ord_mut(order) / indexed_iter(order) / indexed_iter_mut(order)
│   ├── unordered engines: iter_unord() / iter_unord_mut()  → UnordTraversal{,Mut} (fold/for_each only)
│   ├── collect_ord(order) / collect_unord                   sequence-order collection into FromArray
│   ├── access: get / get_mut / view / view_mut
│   ├── subviews: axis(axis) → AxisView/AxisViewMut (fluent: lanes/chunks/windows/iter)
│   ├── tiles: exact_chunks / windows (+_mut variants)       → Tiles/TilesMut/WindowsMut
│   └── map(f) → Map                                         lazy elementwise (collect_ord/collect_unord)
├── ArrayView / ArrayViewMut         borrowed-memory arrays (try_from_slice)
├── Array<O, L>                      owned arrays (StableStorage)
├── RawArrayParts                    construction/validation boundary
│
├── OffsetIter / OffsetIterMut       ordered pull iterators (fast fold override; the glue protocol)
├── Indexed<I, Sh>                   (position, item) pairing adaptor — currently zips two parallel
│   │                                enumerations that must agree
│   └── [ ] redesign: indexed should inherit order / positions should ride traversal unsuppressed
├── UnordTraversal{,Mut}             unordered engines (internal iteration only)
├── FromArray                        trait: collect targets (Vec etc.)
│
├── AxisIter/AxisIterMut, AxisChunksIter{,Mut}                 single-axis iterators — order-degenerate, exempt
├── Tiles / TilesMut                 subview grids (lanes/windows/exact_chunks all return these)
│   ├── into_iter_in(order)                                    the only iteration entry
│   └── indexed(order)           [ ] currently re-chooses order; should inherit
└── WindowsMut                       fused producer+iterator, order baked at construction
                                     [ ] shape undecided: constructor-takes-order vs terminal seal
```

## Layer 3: lockstep — nd-zip

```
nd-zip
├── Producer                         unsafe trait: anything zip can enumerate (arrays, tiles, Indices)
│   └── into_items(order)            order passed DOWN from zip at consumption time
├── SplitProducer                    splittable producers (for zip split_at)
├── Zip<P...>                        N-ary lockstep product (up to arity K via macros)
│   ├── .and() / try_and()           extend with shape checking
│   ├── iter_ord(order) / iter_unord() → ZipIter         engines: fold/for_each
│   └── split_at(axis, index)        divide the product
├── ZipIter                          the engine: canonical enumeration when ordered,
│   │                                memory-optimal when unordered
│   └── [ ] unordered zip benefits unmeasured; no iter_unord benches
└── ZipError
```

## Leaf crates

```
nd-owned     OwnedBuf<T>                                  owning buffer storage
nd-cow       CowArray + ToOwnedArray                      copy-on-write (materializes row-major)
nd-shared    ArcArray / RcArray                           shared ownership, ensure_unique copy-out
nd-bits      BitSlice/BitCursor + BitWord                 bit-packed storage elements
```

## Unbuilt nodes (the dashed lines)

```
[ ] nd-array facade                  ergonomic layer: ordered-by-default bare names, for-loop
    │                                iteration restored; where user expectations live
[ ] nd-numpy facade                  NumPy-compatible API imitation layer
│
[ ] lazy evaluation                  elementwise fusion; Map exists but doesn't compose/fuse yet
│   └── scatter materialization:     unordered traversal writing into correct positions —
│                                    ordered output at memory-optimal speed (the cheat)
[ ] lanes/SIMD specialization        contiguous-run vectorization beyond what LLVM sees today
[ ] parallel engines                 unordered traversal is parallelism-ready by contract;
│                                    deterministic-reduction grouping designed but not implemented
[ ] sections API                     multi-axis sequence of multi-axis subviews (batched attention case);
│                                    exists degenerately via exact_chunks with unit axes
[ ] non-rectangular index spaces     sparse/masked/triangular; would stress Indices-as-rectangle
│                                    (future: arr.indices() derived from index space)
[ ] sequence leaf APIs               serialization/flattening — the only place Order params
│                                    were meant to live long-term
[ ] position-aware traversal         expose positions alongside offsets inside the fold machinery;
│                                    indexed becomes unsuppression instead of parallel enumeration
│
[ ] perf work                        subview stepping 3-10x behind master (lanes/chunks/windows/indexed);
│                                    exact_chunks per-tile overhead undiagnosed;
│                                    no transposed-memory or iter_unord benchmarks exist
│
[!] lane_plan deletion decision      dead verified machinery; overlaps unordered_plan
[!] WindowsMut shape                 fused producer+iterator, order frozen at construction
```

## Reading the map

Dependency order is bottom-up in layering but the abstraction inversion is: nd-layout
owns all semantics (no memory knowledge), nd-storage owns all memory (no shape knowledge),
nd-core joins them. Iteration order is explicit everywhere below the facades; the facades
are where defaults will live. Anything marked `[!]` is a decision owed, not work owed.
