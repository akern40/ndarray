# ndarray iteration survey

Reference survey of upstream `ndarray` on `master`. This is design evidence, not a specification to copy.
The central architectural fact is that ndarray distinguishes ordered sequential `Iterator`s from unordered
multidimensional `NdProducer`s.

## Element iteration

### Sequential element iterators

| API | item | order | mutable variant |
|---|---|---|---|
| `.iter()` | `&A` | logical order, rightmost index fastest | `.iter_mut()` yields `&mut A` |
| `.indexed_iter()` | `(index, &A)` | logical order | `.indexed_iter_mut()` yields `(index, &mut A)` |
| `IntoIterator for &ArrayBase` | `&A` | same as `.iter()` | `&mut ArrayBase` yields `&mut A` |
| `IntoIterator` for views | `&A` | same as `.iter()` | mutable views yield `&mut A` |
| `IntoIterator` for owning arrays | `A` | consuming logical traversal | no separate mutable form |

Internally `Iter` and `IterMut` are already two-way strategy enums: contiguous arrays use slice iteration,
while other layouts use counted multidimensional positional iteration. This validates the idea that
pair-specific traversal implementations are necessary, though ndarray hides the dispatch internally.

### Index-only traversal support

| API | behavior |
|---|---|
| `indices(shape)` | logical index producer in logical order |
| `indices_of(array)` | same using an array's shape |
| `indices_iter_f(shape)` | first-axis-fastest/Fortran-like logical index traversal |
| `Zip::indexed(p)` | zips indices with another producer |

`Indices` is itself an `NdProducer`. Its produced positional value is an index rather than a memory
pointer, useful evidence that traversal state need not be a physical address.

### Bulk element traversal

| API | notes |
|---|---|
| `.fold` / `.for_each` / `.map` / `.map_mut` | arbitrary-order reference traversal |
| `.mapv` / `.mapv_into` / `.mapv_inplace` / `.map_inplace` | by-value or in-place variants |
| `.zip_mut_with` | binary elementwise mutable update |

These methods explicitly permit arbitrary order even though `.iter()` promises logical order. ndarray
therefore already has unordered traversal semantics; they are just distributed across method-level APIs.

### `Zip`

`Zip` is ndarray's central multidimensional lockstep traversal abstraction. It accepts up to nine
producers using chained `.and` calls and supports broadcasting through `.and_broadcast`.

Operations include:

- `for_each`, `fold`, `fold_while`, `all`, `any`;
- `map_collect` and `map_assign_into`;
- the `azip!` macro shorthand.

Important properties:

- visitation order is unspecified;
- inputs may yield different item types;
- shapes must match unless broadcasting is used;
- producers may yield elements or subarrays;
- compatible memory layouts enable substantially better fused traversal and sometimes vectorization.

`Zip` is the closest upstream analogue to a multi-input traversal plan, but it mixes producer adaptation,
shape agreement, scheduling, and parallel conversion in one API family.

## Parallel element iteration

With `rayon`:

| API | item/result |
|---|---|
| `.par_iter()` / `.par_iter_mut()` | parallel shared or mutable element traversal |
| `ArrayView::into_par_iter()` / mutable view equivalent | parallel view traversal |
| `Zip::into_par_iter()` | parallel lockstep producer traversal |
| `.par_map_inplace` / `.par_mapv_inplace` | direct parallel in-place maps |
| `Zip::par_for_each` / `par_map_collect` / `par_map_assign_into` / `par_fold` | direct parallel zip operations |

Parallel whole-array element iterators are unindexed Rayon iterators. There is no direct parallel indexed
element iterator; indexed parallel traversal is constructed indirectly, commonly through `Zip::indexed`,
with additional overhead.

## Subarray iteration

Subarray iterators yield array views rather than elements.

### Lanes

| API | item | mutable variant |
|---|---|---|
| `.lanes(axis)` | one-dimensional shared lane views | `.lanes_mut(axis)` yields mutable lane views |
| `.rows()` | row views, equivalent to lanes along axis 1 | `.rows_mut()` |
| `.columns()` | column views, equivalent to lanes along axis 0 | `.columns_mut()` |

A lane varies only the selected axis. The producer shape is the input shape with that axis removed.

### Axis subviews and chunks

| API | item | mutable variant |
|---|---|---|
| `.axis_iter(axis)` | rank-reduced subviews | `.axis_iter_mut(axis)` |
| `.outer_iter()` | legacy/deprecated axis-zero form | `.outer_iter_mut()` |
| `.axis_chunks_iter(axis, size)` | same-rank non-overlapping chunks | mutable variant exists |
| `.exact_chunks(shape)` | same-rank exact non-overlapping n-dimensional chunks | mutable variant exists |

Axis chunks may have a smaller final chunk. Exact chunks omit all remainders.

### Windows

| API | item | mutable variant |
|---|---|---|
| `.windows(shape)` | overlapping same-rank views | none |
| `.windows_with_stride(shape, stride)` | strided overlapping views | none |
| `.axis_windows(axis, size)` | overlapping windows along one axis | none |
| `.axis_windows_with_stride(axis, size, stride)` | strided axis windows | none |

No mutable window iterator exists because overlapping mutable subviews would alias.

## Parallel subarray iteration

Direct Rayon support exists for:

- `AxisIter` and `AxisIterMut`;
- `AxisChunksIter` and `AxisChunksIterMut`.

These are indexed parallel iterators, unlike unindexed whole-array element parallel iterators.

There are no direct Rayon implementations for lanes, exact chunks, windows, or axis windows. Those types
often implement `NdProducer`, so they can participate in `Zip`, and `Zip` can be parallelized. This
producer-to-Zip-to-parallel route is indirect and is a negative design lesson for this rewrite.

## `NdProducer`

`NdProducer` represents a multidimensional set of items rather than a sequence. It:

- has no fixed correspondence to a visitation sequence;
- can be split along an axis;
- may yield elements or multidimensional subviews;
- is usually iterable but is not itself necessarily an iterator.

This is the key conceptual precedent: arrays are multidimensional sets first, and ordered sequences are
only one traversal mode. Producer splitting is also the natural input to parallel scheduling.

## Design implications for this rewrite

- Preserve the distinction between unordered multidimensional traversal and ordered sequential iteration.
- Do not copy the scattering of lanes, chunks, windows, `Zip`, and parallel conversion across unrelated
  APIs.
- Treat element traversal, subarray/outer traversal, and multi-producer lockstep traversal as related
  modes over producer-like compositions.
- Parallelism should consume suitable traversal structure; it should not require a separate mandatory
  implementation axis for every layout/storage pair.
- Mutable subarray traversal depends on disjointness, not merely element multiplicity.
- Indexed traversal can treat logical indices as produced values rather than memory positions.
