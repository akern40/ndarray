use divan::Bencher;
use nd_core::ArrayView;
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{Order, ShapeN};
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(
        array.iter_ord(Order::RowMajor).sum::<u64>(),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.iter_ord(Order::RowMajor).sum::<u64>(),
    );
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    let (rows, remainder) = data.as_chunks::<ROW_STRIDE>();
    let empty: &[u64] = &[];
    assert_eq!(remainder, empty);
    let expected = rows
        .iter()
        .flat_map(|row| row.iter().take(COLS))
        .sum::<u64>();
    assert_eq!(array.iter_ord(Order::RowMajor).sum::<u64>(), expected);

    bench_with(
        bencher,
        || &array,
        |array| array.iter_ord(Order::RowMajor).sum::<u64>(),
    );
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, origin) else {
        unreachable!()
    };
    assert_eq!(
        array.iter_ord(Order::RowMajor).sum::<u64>(),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| array.iter_ord(Order::RowMajor).sum::<u64>(),
    );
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc.wrapping_add(x)),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .iter_ord(Order::RowMajor)
                .fold(0_u64, |acc, &x| acc.wrapping_add(x))
        },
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc.wrapping_add(x)),
        array.iter_ord(Order::RowMajor).sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .iter_ord(Order::RowMajor)
                .fold(0_u64, |acc, &x| acc.wrapping_add(x))
        },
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc.wrapping_add(x)),
        array.iter_ord(Order::RowMajor).sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .iter_ord(Order::RowMajor)
                .fold(0_u64, |acc, &x| acc.wrapping_add(x))
        },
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, origin) else {
        unreachable!()
    };
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc.wrapping_add(x)),
        data.iter().sum::<u64>()
    );

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .iter_ord(Order::RowMajor)
                .fold(0_u64, |acc, &x| acc.wrapping_add(x))
        },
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            (&**array)
                .into_iter_ord(Order::RowMajor)
                .map(|&x| x.wrapping_mul(3).wrapping_add(1))
                .into_iter()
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
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            (&**array)
                .into_iter_ord(Order::RowMajor)
                .map(|&x| x.wrapping_mul(3).wrapping_add(1))
                .into_iter()
                .collect::<Vec<_>>()
        },
    );
}

#[divan::bench]
fn contiguous_lanes_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .axis(1)
                .lanes()
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, lane| {
                    acc.wrapping_add(
                        lane.iter_ord(Order::RowMajor)
                            .fold(0_u64, |s, &x| s.wrapping_add(x)),
                    )
                })
        },
    );
}

#[divan::bench]
fn contiguous_axis_iter_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            array.axis(0).iter().fold(0_u64, |acc, row| {
                acc.wrapping_add(
                    row.iter_ord(Order::RowMajor)
                        .fold(0_u64, |s, &x| s.wrapping_add(x)),
                )
            })
        },
    );
}

#[divan::bench]
fn contiguous_exact_chunks_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .exact_chunks(&ShapeN::new([8, 8]))
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, chunk| {
                    acc.wrapping_add(
                        chunk
                            .iter_ord(Order::RowMajor)
                            .fold(0_u64, |s, &x| s.wrapping_add(x)),
                    )
                })
        },
    );
}

#[divan::bench]
fn contiguous_windows_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .windows(&ShapeN::new([4, 4]))
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, win| {
                    acc.wrapping_add(
                        win.iter_ord(Order::RowMajor)
                            .fold(0_u64, |s, &x| s.wrapping_add(x)),
                    )
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_lanes_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.lanes(ndarray::Axis(1))
                .into_iter()
                .fold(0_u64, |acc, lane| {
                    acc.wrapping_add(lane.fold(0_u64, |s, &x| s.wrapping_add(x)))
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_axis_iter_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.axis_iter(ndarray::Axis(0)).fold(0_u64, |acc, row| {
                acc.wrapping_add(row.fold(0_u64, |s, &x| s.wrapping_add(x)))
            })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_exact_chunks_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.exact_chunks((8, 8))
                .into_iter()
                .fold(0_u64, |acc, chunk| {
                    acc.wrapping_add(chunk.fold(0_u64, |s, &x| s.wrapping_add(x)))
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_windows_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.windows((4, 4)).into_iter().fold(0_u64, |acc, win| {
                acc.wrapping_add(win.fold(0_u64, |s, &x| s.wrapping_add(x)))
            })
        },
    );
}

#[divan::bench]
fn contiguous_axis_windows_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .axis(0)
                .windows(4)
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, win| {
                    acc.wrapping_add(
                        win.iter_ord(Order::RowMajor)
                            .fold(0_u64, |s, &x| s.wrapping_add(x)),
                    )
                })
        },
    );
}

#[divan::bench]
fn contiguous_windows_step_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .windows(&ShapeN::new([4, 4]))
                .step(&[2, 2])
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, win| {
                    acc.wrapping_add(
                        win.iter_ord(Order::RowMajor)
                            .fold(0_u64, |s, &x| s.wrapping_add(x)),
                    )
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_axis_windows_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.axis_windows(ndarray::Axis(0), 4)
                .into_iter()
                .fold(0_u64, |acc, win| {
                    acc.wrapping_add(win.fold(0_u64, |s, &x| s.wrapping_add(x)))
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_windows_step_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.windows_with_stride((4, 4), (2, 2))
                .into_iter()
                .fold(0_u64, |acc, win| {
                    acc.wrapping_add(win.fold(0_u64, |s, &x| s.wrapping_add(x)))
                })
        },
    );
}

#[divan::bench]
fn contiguous_indexed_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || &array,
        |array| {
            array
                .indexed_iter(Order::RowMajor)
                .fold(0_u64, |acc, ([r, c], &x)| {
                    acc.wrapping_add(x.wrapping_add((r + c) as u64))
                })
        },
    );
}

#[divan::bench]
fn ndarray_contiguous_indexed_fold_sum(bencher: Bencher<'_, '_>) {
    let data = contiguous_data();
    let Ok(view) = ArrayView2::from_shape((ROWS, COLS), &data) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || view,
        |view| {
            view.indexed_iter().fold(0_u64, |acc, ((r, c), &x)| {
                acc.wrapping_add(x.wrapping_add((r + c) as u64))
            })
        },
    );
}
