use divan::Bencher;
use nd_core::{ArrayBase, StridedPlan};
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

#[expect(
    clippy::disallowed_methods,
    reason = "centralized helper that black-boxes benchmark inputs"
)]
fn bench_with<I, O, G, B>(bencher: Bencher<'_, '_>, mut gen_input: G, routine: B)
where
    G: FnMut() -> I,
    B: FnMut(I) -> O,
{
    bencher
        .with_inputs(|| divan::black_box(gen_input()))
        .bench_local_values(routine);
}

#[divan::bench]
fn raw_slice_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let slice = data.as_slice();

    bench_with(bencher, || slice, |data| data.iter().sum::<u64>());
}

#[divan::bench]
fn ndarray_contiguous_iter_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(bencher, || view, |view| view.iter().sum::<u64>());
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

    bench_with(bencher, || &array, |array| array.iter().sum::<u64>());
}

#[divan::bench]
fn raw_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let slice = data.as_slice();

    bench_with(
        bencher,
        || slice,
        |data| {
            let (rows, _) = data.as_chunks::<ROW_STRIDE>();
            rows.iter()
                .flat_map(|row| {
                    let Some(head) = row.first_chunk::<COLS>() else {
                        unreachable!()
                    };
                    head.iter()
                })
                .sum::<u64>()
        },
    );
}

#[divan::bench]
fn ndarray_row_strided_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS).strides((ROW_STRIDE, 1)), &data) else {
        unreachable!()
    };

    bench_with(bencher, || view, |view| view.iter().sum::<u64>());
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

    bench_with(bencher, || &array, |array| array.iter().sum::<u64>());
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

    bench_with(bencher, || &array, |array| array.iter().sum::<u64>());
}

#[divan::bench]
fn strided_plan_unordered_4d(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([4, 8, 16, 32]),
        StridesN::new([-16, 1, -128, 1024]),
    ) else {
        unreachable!()
    };

    bench_with(bencher, || &layout, StridedPlan::unordered);
}

#[divan::bench]
fn strided_plan_ordered_4d(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([4, 8, 16, 32]),
        StridesN::new([4096, 512, 32, 1]),
    ) else {
        unreachable!()
    };

    bench_with(bencher, || &layout, StridedPlan::ordered);
}
