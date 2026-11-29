//! Benchmarks for [`SliceView`] performance, mainly iteration.

use divan::Bencher;
use nd_array::{SliceStridedRunTraversal, SliceStridedTraversal, SliceView, SliceViewExt};
use nd_blocked_layout::BlockedLayout;
use nd_core::ArrayBase;
use nd_layout::ShapeN;
use nd_paged_storage::PagedStorage;
use nd_storage::RefRunAccess;
use nd_strided_layout::{StridedLayout, StridedRunTraversal};
use ndarray::{Array2, ArrayView2, ShapeBuilder};

const ROWS: usize = 128;
const COLS: usize = 128;
const ROW_STRIDE: usize = COLS * 2;
const STRIDED_LEN: usize = (ROWS - 1) * ROW_STRIDE + COLS;

fn contiguous_data() -> Vec<u64> {
    (0..ROWS * COLS).map(|value| value as u64).collect()
}

fn strided_data() -> Vec<u64> {
    (0..STRIDED_LEN).map(|value| value as u64).collect()
}

fn contiguous_layout() -> StridedLayout<2> {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([ROWS, COLS]), [COLS.cast_signed(), 1])
    else {
        unreachable!()
    };
    layout
}

fn row_strided_data_sum(data: &[u64]) -> u64 {
    data.iter()
        .enumerate()
        .filter(|(position, _)| position % ROW_STRIDE < COLS)
        .map(|(_, value)| *value)
        .sum()
}

fn reversed_axes_values(data: &[u64]) -> Vec<u64> {
    let (rows, remainder) = data.as_chunks::<COLS>();
    assert_eq!(remainder.len(), 0);

    let mut values = Vec::new();
    for column in 0..COLS {
        for row in rows {
            let Some(value) = row.get(column) else {
                unreachable!()
            };
            values.push(*value);
        }
    }
    values
}

fn reversed_row_strided_values(data: &[u64]) -> Vec<u64> {
    let mut values = Vec::new();
    for column in 0..COLS {
        for row in 0..ROWS {
            let Some(value) = data.get(row * ROW_STRIDE + column) else {
                unreachable!()
            };
            values.push(*value);
        }
    }
    values
}

fn row_strided_layout() -> StridedLayout<2> {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([ROWS, COLS]), [ROW_STRIDE.cast_signed(), 1])
    else {
        unreachable!()
    };
    layout
}

fn negative_stride_layout() -> StridedLayout<2> {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([ROWS, COLS]), [-(COLS.cast_signed()), -1])
    else {
        unreachable!()
    };
    layout
}

fn broadcast_layout() -> StridedLayout<2> {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([ROWS, COLS]), [COLS.cast_signed(), 0])
    else {
        unreachable!()
    };
    layout
}

fn blocked_layout() -> BlockedLayout<2> {
    let Some(layout) = BlockedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        ShapeN::new([4, 4]),
        [(COLS * 4).cast_signed(), 16],
        [4, 1],
    ) else {
        unreachable!()
    };
    layout
}

fn paged_storage(data: &[u64], page_len: usize) -> PagedStorage<u64> {
    let Some(mut storage) = PagedStorage::new_filled(data.len(), page_len, 0) else {
        unreachable!()
    };
    for (position, value) in data.iter().enumerate() {
        let Some(element) = nd_storage::MutAccess::get_mut(&mut storage, &position) else {
            unreachable!()
        };
        *element = *value;
    }
    storage
}

#[divan::bench]
fn slice_view_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(view.iter().copied().sum::<u64>(), data.iter().sum::<u64>());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_contiguous_forward_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    let Some(forward) = view.forward_iter() else {
        unreachable!()
    };
    assert_eq!(forward.copied().sum::<u64>(), data.iter().sum::<u64>());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        let Some(forward) = view.forward_iter() else {
            unreachable!()
        };
        divan::black_box(forward.copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_contiguous_planned_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedTraversal).copied().sum::<u64>(),
        data.iter().sum::<u64>()
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter_with(SliceStridedTraversal).copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_contiguous_run_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedRunTraversal)
            .copied()
            .sum::<u64>(),
        data.iter().sum::<u64>()
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(
            view.iter_with(SliceStridedRunTraversal)
                .copied()
                .sum::<u64>(),
        );
    });
}

#[divan::bench]
fn rust_slice_contiguous_to_vec(bencher: Bencher<'_, '_>) {
    let data = divan::black_box(contiguous_data());

    bencher.bench_local(|| {
        divan::black_box(Vec::from(data.as_slice()));
    });
}

#[divan::bench]
fn slice_view_contiguous_iter_collect(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(view.iter().copied().collect::<Vec<_>>(), data);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().collect::<Vec<_>>());
    });
}

#[divan::bench]
fn slice_view_contiguous_run_iter_collect(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedRunTraversal)
            .copied()
            .collect::<Vec<_>>(),
        data
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(
            view.iter_with(SliceStridedRunTraversal)
                .copied()
                .collect::<Vec<_>>(),
        );
    });
}

#[divan::bench]
fn ndarray_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected_sum = data.iter().sum::<u64>();
    let Ok(array) = Array2::from_shape_vec((ROWS, COLS), data) else {
        unreachable!()
    };
    assert_eq!(array.iter().copied().sum::<u64>(), expected_sum);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn rust_slice_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = divan::black_box(contiguous_data());

    bencher.bench_local(|| {
        divan::black_box(data.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Some(view) = SliceView::try_new(&data, row_strided_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter().copied().sum::<u64>(),
        row_strided_data_sum(&data)
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_row_strided_planned_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Some(view) = SliceView::try_new(&data, row_strided_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedTraversal).copied().sum::<u64>(),
        row_strided_data_sum(&data)
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter_with(SliceStridedTraversal).copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_row_strided_run_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Some(view) = SliceView::try_new(&data, row_strided_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedRunTraversal)
            .copied()
            .sum::<u64>(),
        row_strided_data_sum(&data)
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(
            view.iter_with(SliceStridedRunTraversal)
                .copied()
                .sum::<u64>(),
        );
    });
}

#[divan::bench]
fn slice_view_row_strided_run_iter_collect(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Some(view) = SliceView::try_new(&data, row_strided_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.iter_with(SliceStridedRunTraversal)
            .copied()
            .sum::<u64>(),
        row_strided_data_sum(&data)
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(
            view.iter_with(SliceStridedRunTraversal)
                .copied()
                .collect::<Vec<_>>(),
        );
    });
}

#[divan::bench]
fn ndarray_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS).strides((ROW_STRIDE, 1)), &data) else {
        unreachable!()
    };
    assert_eq!(
        view.iter().copied().sum::<u64>(),
        row_strided_data_sum(&data)
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_reversed_axes_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    let reversed = view.reverse_axes();
    let expected = reversed_axes_values(&data);
    assert_eq!(reversed.iter().copied().collect::<Vec<_>>(), expected);
    let reversed = divan::black_box(reversed);

    bencher.bench_local(|| {
        divan::black_box(reversed.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_reversed_axes_run_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    let reversed = view.reverse_axes();
    assert_eq!(
        reversed
            .iter_with(SliceStridedRunTraversal)
            .copied()
            .sum::<u64>(),
        data.iter().sum::<u64>()
    );
    let reversed = divan::black_box(reversed);

    bencher.bench_local(|| {
        divan::black_box(
            reversed
                .iter_with(SliceStridedRunTraversal)
                .copied()
                .sum::<u64>(),
        );
    });
}

#[divan::bench]
fn ndarray_reversed_axes_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected = reversed_axes_values(&data);
    let Ok(array) = Array2::from_shape_vec((ROWS, COLS), data) else {
        unreachable!()
    };
    let reversed = array.view().reversed_axes();
    assert_eq!(reversed.iter().copied().collect::<Vec<_>>(), expected);
    let reversed = divan::black_box(reversed);

    bencher.bench_local(|| {
        divan::black_box(reversed.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_reversed_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let Some(view) = SliceView::try_new(&data, row_strided_layout(), 0) else {
        unreachable!()
    };
    let reversed = view.reverse_axes();
    let expected = reversed_row_strided_values(&data);
    assert_eq!(reversed.iter().copied().collect::<Vec<_>>(), expected);
    let reversed = divan::black_box(reversed);

    bencher.bench_local(|| {
        divan::black_box(reversed.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn ndarray_reversed_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = strided_data();
    let expected = reversed_row_strided_values(&data);
    let Ok(strided) = ArrayView2::from_shape((ROWS, COLS).strides((ROW_STRIDE, 1)), &data) else {
        unreachable!()
    };
    let reversed = strided.reversed_axes();
    assert_eq!(reversed.iter().copied().collect::<Vec<_>>(), expected);
    let reversed = divan::black_box(reversed);

    bencher.bench_local(|| {
        divan::black_box(reversed.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_contiguous_indexed_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        view.indexed_iter().map(|(_, value)| *value).sum::<u64>(),
        data.iter().sum::<u64>()
    );
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.indexed_iter().map(|(_, value)| *value).sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_contiguous_iter_manual_next_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(view.iter().copied().sum::<u64>(), data.iter().sum::<u64>());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        let mut sum = 0_u64;
        let mut iter = view.iter();
        for _ in 0..ROWS * COLS {
            match iter.next() {
                Some(value) => sum = sum.wrapping_add(*value),
                None => unreachable!(),
            }
        }
        divan::black_box(sum);
    });
}

#[divan::bench]
fn slice_view_negative_stride_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let origin = data.len() - 1;
    let Some(view) = SliceView::try_new(&data, negative_stride_layout(), origin) else {
        unreachable!()
    };
    assert_eq!(view.iter().copied().sum::<u64>(), data.iter().sum::<u64>());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_zero_stride_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, broadcast_layout(), 0) else {
        unreachable!()
    };
    let expected = data
        .iter()
        .take(ROWS * COLS)
        .step_by(COLS)
        .copied()
        .sum::<u64>()
        .wrapping_mul(COLS as u64);
    assert_eq!(view.iter().copied().sum::<u64>(), expected);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn slice_view_blocked_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(view) = SliceView::try_new(&data, blocked_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(view.iter().copied().sum::<u64>(), data.iter().sum::<u64>());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().copied().sum::<u64>());
    });
}

#[divan::bench]
fn paged_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected = data.iter().sum::<u64>();
    let storage = paged_storage(&data, 97);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(array.iter().copied().sum::<u64>(), expected);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter().copied().sum::<u64>());
    });
}

fn paged_short_run_storage_sum(storage: &PagedStorage<u64>, len: usize) -> u64 {
    let mut position = 0_usize;
    let mut remaining = len;
    let mut sum = 0_u64;
    while remaining > 0 {
        let Some(run) = storage.run(&position, remaining) else {
            unreachable!()
        };
        assert_ne!(run.len(), 0);
        sum = run
            .iter()
            .fold(sum, |accum, value| accum.wrapping_add(*value));
        let Some(next_position) = position.checked_add(run.len()) else {
            unreachable!()
        };
        position = next_position;
        let Some(next_remaining) = remaining.checked_sub(run.len()) else {
            unreachable!()
        };
        remaining = next_remaining;
    }
    sum
}

fn paged_measured_run_storage_sum(storage: &PagedStorage<u64>, len: usize) -> u64 {
    let mut position = 0_usize;
    let mut remaining = len;
    let mut sum = 0_u64;
    while remaining > 0 {
        let Some(available) = storage.contiguous_len(position) else {
            unreachable!()
        };
        let len = available.min(remaining);
        assert_ne!(len, 0);
        let Some(run) = storage.slice(position, len) else {
            unreachable!()
        };
        sum = run
            .iter()
            .fold(sum, |accum, value| accum.wrapping_add(*value));
        let Some(next_position) = position.checked_add(len) else {
            unreachable!()
        };
        position = next_position;
        let Some(next_remaining) = remaining.checked_sub(len) else {
            unreachable!()
        };
        remaining = next_remaining;
    }
    sum
}

#[divan::bench(args = [7, 17, 97])]
fn paged_storage_short_run_fold_sum(bencher: Bencher<'_, '_>, page_len: usize) {
    let data = contiguous_data();
    let storage = paged_storage(&data, page_len);
    let len = data.len();
    assert_eq!(
        paged_short_run_storage_sum(&storage, len),
        data.iter().sum::<u64>()
    );
    let storage = divan::black_box(storage);

    bencher.bench_local(|| {
        divan::black_box(paged_short_run_storage_sum(&storage, len));
    });
}

#[divan::bench(args = [7, 17, 97])]
fn paged_storage_measured_run_fold_sum(bencher: Bencher<'_, '_>, page_len: usize) {
    let data = contiguous_data();
    let storage = paged_storage(&data, page_len);
    let len = data.len();
    assert_eq!(
        paged_measured_run_storage_sum(&storage, len),
        data.iter().sum::<u64>()
    );
    let storage = divan::black_box(storage);

    bencher.bench_local(|| {
        divan::black_box(paged_measured_run_storage_sum(&storage, len));
    });
}

#[divan::bench]
fn paged_contiguous_run_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected = data.iter().sum::<u64>();
    let storage = paged_storage(&data, 97);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        array.iter_with(StridedRunTraversal).copied().sum::<u64>(),
        expected
    );
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter_with(StridedRunTraversal).copied().sum::<u64>());
    });
}

#[divan::bench]
fn paged_contiguous_run_iter_manual_next_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected = data.iter().sum::<u64>();
    let storage = paged_storage(&data, 97);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        array.iter_with(StridedRunTraversal).copied().sum::<u64>(),
        expected
    );
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        let mut sum = 0_u64;
        let mut iter = array.iter_with(StridedRunTraversal);
        for _ in 0..ROWS * COLS {
            match iter.next() {
                Some(value) => sum = sum.wrapping_add(*value),
                None => unreachable!(),
            }
        }
        divan::black_box(sum);
    });
}

#[divan::bench]
fn paged_contiguous_run_iter_collect(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let storage = paged_storage(&data, 97);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(
        array
            .iter_with(StridedRunTraversal)
            .copied()
            .collect::<Vec<_>>(),
        data
    );
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(
            array
                .iter_with(StridedRunTraversal)
                .copied()
                .collect::<Vec<_>>(),
        );
    });
}

#[divan::bench]
fn paged_contiguous_iter_manual_next_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let expected = data.iter().sum::<u64>();
    let storage = paged_storage(&data, 97);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_layout(), 0) else {
        unreachable!()
    };
    assert_eq!(array.iter().copied().sum::<u64>(), expected);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        let mut sum = 0_u64;
        let mut iter = array.iter();
        for _ in 0..ROWS * COLS {
            match iter.next() {
                Some(value) => sum = sum.wrapping_add(*value),
                None => unreachable!(),
            }
        }
        divan::black_box(sum);
    });
}

fn main() {
    divan::main();
}
