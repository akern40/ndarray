use divan::Bencher;
use nd_core::ArrayBase;
use nd_layout::ShapeN;
use nd_strided::{StridedLayout, StridesN};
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
fn contiguous_reduce_sum(bencher: Bencher<'_, '_>) {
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
    assert_eq!(
        array.reduce(0_u64, |acc, &x| acc + x),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_u64, |acc, &x| acc + x),
    );
}

#[divan::bench]
fn row_strided_reduce_sum(bencher: Bencher<'_, '_>) {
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
    assert_eq!(
        array.reduce(0_u64, |acc, &x| acc + x),
        array.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_u64, |acc, &x| acc + x),
    );
}

#[divan::bench]
fn ndarray_non_unit_stride_iter_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS).strides((ROW_STRIDE, 2)), &data) else {
        unreachable!()
    };

    bench_with(bencher, || view, |view| view.iter().sum::<u64>());
}

#[divan::bench]
fn non_unit_stride_reduce_sum(bencher: Bencher<'_, '_>) {
    let data = row_strided_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([ROW_STRIDE.cast_signed(), 2]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(
        array.reduce(0_u64, |acc, &x| acc + x),
        array.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_u64, |acc, &x| acc + x),
    );
}

#[divan::bench]
fn reversed_dense_reduce_sum(bencher: Bencher<'_, '_>) {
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
    assert_eq!(
        array.reduce(0_u64, |acc, &x| acc + x),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_u64, |acc, &x| acc + x),
    );
}

#[divan::bench]
fn raw_slice_map_collect_vec(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let slice = data.as_slice();

    bench_with(
        bencher,
        || slice,
        |data| {
            data.iter()
                .map(|&x| x.wrapping_mul(3).wrapping_add(1))
                .collect::<Vec<_>>()
        },
    );
}

#[divan::bench]
fn contiguous_map_collect_vec(bencher: Bencher<'_, '_>) {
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

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .map(|&x| x.wrapping_mul(3).wrapping_add(1))
                .collect::<Vec<_>>()
        },
    );
}

#[divan::bench]
fn row_strided_map_collect_vec(bencher: Bencher<'_, '_>) {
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

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .map(|&x| x.wrapping_mul(3).wrapping_add(1))
                .collect::<Vec<_>>()
        },
    );
}

#[divan::bench]
fn bit_slice_contiguous_reduce_ones(bencher: Bencher<'_, '_>) {
    let total_bits = ROWS * COLS;
    let words: Vec<u64> = (0..(total_bits / 64) as u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let Some(bits) = nd_storage::BitSlice::new(&words, total_bits) else {
        unreachable!()
    };
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(bits, layout, 0) else {
        unreachable!()
    };
    let expected: usize = words.iter().map(|w| w.count_ones() as usize).sum();
    assert_eq!(
        array.reduce(0_usize, |acc, b| acc + usize::from(b)),
        expected
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_usize, |acc, b| acc + usize::from(b)),
    );
}
