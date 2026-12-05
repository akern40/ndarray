use divan::Bencher;
use nd_core::ArrayBase;
use nd_layout::{ShapeN, StridedLayout, StridesN};
use ndarray::{ArrayView2, ShapeBuilder};

const ROWS: usize = 128;
const COLS: usize = 128;
const ROW_STRIDE: usize = COLS * 2;

fn contiguous_data() -> Vec<u64> {
    (0..(ROWS * COLS) as u64).collect()
}

fn row_strided_data() -> Vec<u64> {
    (0..(ROWS * ROW_STRIDE) as u64).collect()
}

fn main() {
    divan::main();
}

#[divan::bench]
fn raw_slice_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let data = divan::black_box(data.as_slice());

    bencher.bench_local(|| {
        divan::black_box(data.iter().sum::<u64>());
    });
}

#[divan::bench]
fn ndarray_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().sum::<u64>());
    });
}

#[divan::bench]
fn contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(array.iter().sum::<u64>(), data.iter().sum::<u64>());
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter().sum::<u64>());
    });
}

#[divan::bench]
fn raw_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let data = divan::black_box(data.as_slice());

    bencher.bench_local(|| {
        let (rows, _) = data.as_chunks::<ROW_STRIDE>();
        divan::black_box(
            rows.iter()
                .flat_map(|row| {
                    let Some(head) = row.first_chunk::<COLS>() else {
                        unreachable!()
                    };
                    head.iter()
                })
                .sum::<u64>(),
        );
    });
}

#[divan::bench]
fn ndarray_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS).strides((ROW_STRIDE, 1)), &data) else {
        unreachable!()
    };
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(view.iter().sum::<u64>());
    });
}

#[divan::bench]
fn row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([ROW_STRIDE.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    let (rows, remainder) = data.as_chunks::<ROW_STRIDE>();
    let empty: &[u64] = &[];
    assert_eq!(remainder, empty);
    let expected = rows
        .iter()
        .flat_map(|row| row.iter().take(COLS))
        .sum::<u64>();
    assert_eq!(array.iter().sum::<u64>(), expected);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter().sum::<u64>());
    });
}

#[divan::bench]
fn reversed_dense_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([-COLS.cast_signed(), -1]),
    ) else {
        unreachable!()
    };
    let origin = ROWS * COLS - 1;
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, origin) else {
        unreachable!()
    };
    assert_eq!(array.iter().sum::<u64>(), data.iter().sum::<u64>());
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(array.iter().sum::<u64>());
    });
}
