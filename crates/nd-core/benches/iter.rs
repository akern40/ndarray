use divan::Bencher;
use nd_core::{ArrayBase, Zip2, Zip3};
use nd_layout::ShapeN;
use nd_strided::{StridedLayout, StridesN};
use ndarray::{ArrayView2, ShapeBuilder, Zip as NdarrayZip};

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
fn raw_slice_zip2_dot(bencher: Bencher<'_, '_>) {
    let a = contiguous_data();
    let b = contiguous_data();
    let sa = a.as_slice();
    let sb = b.as_slice();

    bench_with(
        bencher,
        || (sa, sb),
        |(a, b)| {
            a.iter()
                .zip(b)
                .fold(0_u64, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn ndarray_zip2_dot(bencher: Bencher<'_, '_>) {
    let a = contiguous_data();
    let b = contiguous_data();
    let Ok(va) = ArrayView2::from_shape((ROWS, COLS), &a) else {
        unreachable!()
    };
    let Ok(vb) = ArrayView2::from_shape((ROWS, COLS), &b) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            NdarrayZip::from(va)
                .and(vb)
                .fold(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn contiguous_zip2_reduce_dot(bencher: Bencher<'_, '_>) {
    let da = contiguous_data();
    let db = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(a) = ArrayBase::try_compose(da.as_slice(), layout, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (&a, &b),
        |(a, b)| {
            let Some(z) = Zip2::try_new(a, b) else {
                unreachable!()
            };
            z.reduce(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn fortran_zip2_reduce_dot(bencher: Bencher<'_, '_>) {
    let da = contiguous_data();
    let db = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([1, ROWS.cast_signed()]),
    ) else {
        unreachable!()
    };
    let Some(a) = ArrayBase::try_compose(da.as_slice(), layout, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (&a, &b),
        |(a, b)| {
            let Some(z) = Zip2::try_new(a, b) else {
                unreachable!()
            };
            z.reduce(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn row_strided_zip2_reduce_dot(bencher: Bencher<'_, '_>) {
    let da = row_strided_data();
    let db = row_strided_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([ROW_STRIDE.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(a) = ArrayBase::try_compose(da.as_slice(), layout, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (&a, &b),
        |(a, b)| {
            let Some(z) = Zip2::try_new(a, b) else {
                unreachable!()
            };
            z.reduce(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn raw_slice_zip3_map_collect_vec(bencher: Bencher<'_, '_>) {
    let da = contiguous_data();
    let db = contiguous_data();
    let dc = contiguous_data();
    let sa = da.as_slice();
    let sb = db.as_slice();
    let sc = dc.as_slice();

    bench_with(
        bencher,
        || (sa, sb, sc),
        |(a, b, c)| {
            a.iter()
                .zip(b)
                .zip(c)
                .map(|((&x, &y), &z)| x.wrapping_mul(y).wrapping_add(z))
                .collect::<Vec<_>>()
        },
    );
}

#[divan::bench]
fn contiguous_zip3_map_collect_vec(bencher: Bencher<'_, '_>) {
    let da = contiguous_data();
    let db = contiguous_data();
    let dc = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(a) = ArrayBase::try_compose(da.as_slice(), layout, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), layout, 0) else {
        unreachable!()
    };
    let Some(c) = ArrayBase::try_compose(dc.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (&a, &b, &c),
        |(a, b, c)| {
            let Some(z) = Zip3::try_new(a, b, c) else {
                unreachable!()
            };
            z.map(|&x, &y, &z| x.wrapping_mul(y).wrapping_add(z))
                .collect::<Vec<_>>()
        },
    );
}
