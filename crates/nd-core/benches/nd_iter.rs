use core::mem::MaybeUninit;
use divan::Bencher;
use nd_core::{ArrayView, ArrayViewMut};
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{LaneLayout, Order, ShapeDyn, ShapeN};
use nd_strided::{StridedLayoutDyn, StridedLayoutN, StridesDyn, StridesN};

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

fn seq_data(len: usize) -> Vec<u64> {
    (0..len as u64).collect()
}

// ============================================================================
// 1. Layouts x Methods (128x128 = 16,384 elements)
// ============================================================================
mod layouts {
    use super::{
        ArrayView, Bencher, IntoNdIter, LaneLayout, NdIter, Order, ShapeDyn, ShapeN,
        StridedLayoutDyn, StridedLayoutN, StridesDyn, StridesN, bench_with, seq_data,
    };

    const ROWS: usize = 128;
    const COLS: usize = 128;

    #[divan::bench]
    fn row_major_ord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_ord(Order::RowMajor)
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn row_major_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn row_major_ord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_ord(Order::RowMajor)
                    .indexed()
                    .fold(0_u64, |acc, (idx, &x)| {
                        acc.wrapping_add(x).wrapping_add((idx[0] ^ idx[1]) as u64)
                    })
            },
        );
    }

    #[divan::bench]
    fn row_major_unord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord().indexed().fold(0_u64, |acc, (idx, &x)| {
                    acc.wrapping_add(x).wrapping_add((idx[0] ^ idx[1]) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn col_major_ord_rowmajor_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_ord(Order::RowMajor)
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn col_major_ord_colmajor_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_ord(Order::ColMajor)
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn col_major_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn col_major_unord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord().indexed().fold(0_u64, |acc, (idx, &x)| {
                    acc.wrapping_add(x).wrapping_add((idx[0] ^ idx[1]) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn row_strided_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS * 2);
        let Some(layout) = StridedLayoutN::try_new(
            ShapeN::new([ROWS, COLS]),
            StridesN::new([(COLS * 2).cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn non_unit_inner_stride_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS * 2);
        let Some(layout) = StridedLayoutN::try_new(
            ShapeN::new([ROWS, COLS]),
            StridesN::new([(COLS * 2).cast_signed(), 2]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn negative_stride_ord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::try_new(
            ShapeN::new([ROWS, COLS]),
            StridesN::new([COLS.cast_signed(), -1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, COLS - 1) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_ord(Order::RowMajor)
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn negative_stride_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::try_new(
            ShapeN::new([ROWS, COLS]),
            StridesN::new([COLS.cast_signed(), -1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, COLS - 1) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn negative_stride_unord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::try_new(
            ShapeN::new([ROWS, COLS]),
            StridesN::new([COLS.cast_signed(), -1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, COLS - 1) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord().indexed().fold(0_u64, |acc, (idx, &x)| {
                    acc.wrapping_add(x).wrapping_add((idx[0] ^ idx[1]) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn broadcast_zero_stride_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(COLS);
        let Some(layout) =
            StridedLayoutN::try_new(ShapeN::new([ROWS, COLS]), StridesN::new([0, 1]))
        else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn dyn_rank_2d_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutDyn::try_new(
            ShapeDyn::new(&[ROWS, COLS]),
            StridesDyn::new(&[COLS.cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view.view(),
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn dyn_rank_2d_unord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutDyn::try_new(
            ShapeDyn::new(&[ROWS, COLS]),
            StridesDyn::new(&[COLS.cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view.view(),
            |v| {
                v.into_iter_unord().indexed().fold(0_u64, |acc, (idx, &x)| {
                    let &[row, col] = idx.as_slice() else {
                        unreachable!()
                    };
                    acc.wrapping_add(x).wrapping_add((row ^ col) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn dyn_rank_2d_unord_fold_indexed(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutDyn::try_new(
            ShapeDyn::new(&[ROWS, COLS]),
            StridesDyn::new(&[COLS.cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view.view(),
            |v| {
                v.into_iter_unord().fold_indexed(0_u64, |acc, idx, &x| {
                    let &[row, col] = idx else { unreachable!() };
                    acc.wrapping_add(x).wrapping_add((row ^ col) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn lane_layout_1d_unit_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = LaneLayout::try_new(ROWS * COLS, 1) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn lane_layout_1d_strided_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS * 2);
        let Some(layout) = LaneLayout::try_new(ROWS * COLS, 2) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }
}

// ============================================================================
// 2. Shapes & Ranks (all ~16,384 elements)
// ============================================================================
mod shapes {
    use super::{
        ArrayView, Bencher, IntoNdIter, NdIter, ShapeN, StridedLayoutN, bench_with, seq_data,
    };

    #[divan::bench]
    fn shape_1d_16384_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(16_384);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([16_384])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn shape_2d_1024x16_skinny_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(1024 * 16);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([1024, 16])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn shape_2d_16x1024_wide_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(16 * 1024);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([16, 1024])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn shape_3d_16x32x32_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(16 * 32 * 32);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([16, 32, 32])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }

    #[divan::bench]
    fn shape_3d_16x32x32_unord_indexed_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(16 * 32 * 32);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([16, 32, 32])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord().indexed().fold(0_u64, |acc, (idx, &x)| {
                    acc.wrapping_add(x)
                        .wrapping_add((idx[0] ^ idx[1] ^ idx[2]) as u64)
                })
            },
        );
    }

    #[divan::bench]
    fn shape_4d_8x8x16x16_unord_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(8 * 8 * 16 * 16);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([8, 8, 16, 16])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.into_iter_unord()
                    .fold(0_u64, |acc, &x| acc.wrapping_add(x))
            },
        );
    }
}

// ============================================================================
// 3. Collection & Sinks & Split (128x128)
// ============================================================================
mod collect_and_split {
    use super::{
        ArrayView, ArrayViewMut, Bencher, IntoNdIter, MaybeUninit, NdIter, ShapeN, StridedLayoutN,
        bench_with, seq_data,
    };

    const ROWS: usize = 128;
    const COLS: usize = 128;

    #[divan::bench]
    fn collect_flat_from_row_major_unord(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let Some(out_layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                let mut out = vec![0_u64; ROWS * COLS];
                let _ = v
                    .into_iter_unord()
                    .map(|&x| x.wrapping_mul(3))
                    .try_scatter_into(&mut out, &out_layout);
                out.first().copied().unwrap_or_else(|| unreachable!())
            },
        );
    }

    #[divan::bench]
    fn collect_flat_from_col_major_unord(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let Some(out_layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                let mut out = vec![0_u64; ROWS * COLS];
                let _ = v
                    .into_iter_unord()
                    .map(|&x| x.wrapping_mul(3))
                    .try_scatter_into(&mut out, &out_layout);
                out.first().copied().unwrap_or_else(|| unreachable!())
            },
        );
    }

    #[divan::bench]
    fn try_collect_into_array_view_mut(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let mut out = vec![0_u64; ROWS * COLS];
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(src) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || src,
            |v| {
                let Some(mut dst) = ArrayViewMut::try_from_slice(&mut out, layout, 0) else {
                    unreachable!()
                };
                let _ = v
                    .into_iter_unord()
                    .map(|&x| x.wrapping_mul(3))
                    .try_collect_into(&mut dst);
                out.first().copied().unwrap_or_else(|| unreachable!())
            },
        );
    }

    #[divan::bench]
    fn try_collect_into_uninit_array_view_mut(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let mut out: Vec<MaybeUninit<u64>> = vec![MaybeUninit::uninit(); ROWS * COLS];
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(src) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || src,
            |v| {
                let Some(dst) = ArrayViewMut::try_from_slice(&mut out, layout, 0) else {
                    unreachable!()
                };
                let _ = v
                    .into_iter_unord()
                    .map(|&x| x.wrapping_mul(3))
                    .try_collect_into_uninit(dst);
                let first = out.first().copied().unwrap_or_else(|| unreachable!());
                // SAFETY: just initialized all elements via TrustedNdIter
                unsafe { first.assume_init() }
            },
        );
    }

    #[divan::bench]
    fn split_at_and_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                let Some((a, b)) = v
                    .into_iter_unord()
                    .axis(0)
                    .and_then(|ax| ax.split_at(ROWS / 2))
                else {
                    unreachable!()
                };
                let sa = a.fold(0_u64, |acc, &x| acc.wrapping_add(x));
                let sb = b.fold(0_u64, |acc, &x| acc.wrapping_add(x));
                sa.wrapping_add(sb)
            },
        );
    }
}

// ============================================================================
// 4. Tiling: exact_chunks across tile sizes & layouts (plan-per-tile cost!)
// ============================================================================
mod tiles_chunks {
    use super::{
        ArrayView, Bencher, IntoNdIter, NdIter, Order, ShapeDyn, ShapeN, StridedLayoutDyn,
        StridedLayoutN, StridesDyn, bench_with, seq_data,
    };

    const ROWS: usize = 128;
    const COLS: usize = 128;

    #[divan::bench(args = [4, 8, 16, 32])]
    fn row_major_exact_chunks_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeN::new([tile, tile]);
        bench_with(
            bencher,
            || (view, chunk),
            |(v, ch)| {
                v.exact_chunks(&ch).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16, 32])]
    fn row_major_exact_chunks_ord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeN::new([tile, tile]);
        bench_with(
            bencher,
            || (view, chunk),
            |(v, ch)| {
                v.exact_chunks(&ch)
                    .into_iter_ord(Order::RowMajor)
                    .fold(0_u64, |acc, t| {
                        acc.wrapping_add(
                            t.into_iter_ord(Order::RowMajor)
                                .fold(0_u64, |a, &x| a.wrapping_add(x)),
                        )
                    })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16, 32])]
    fn col_major_exact_chunks_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeN::new([tile, tile]);
        bench_with(
            bencher,
            || (view, chunk),
            |(v, ch)| {
                v.exact_chunks(&ch).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16, 32])]
    fn row_major_exact_chunks_planned_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeN::new([tile, tile]);
        bench_with(
            bencher,
            || (view, chunk),
            |(v, ch)| {
                let planned = v.exact_chunks(&ch).plan();
                (&planned).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16])]
    fn dyn_rank_exact_chunks_unplanned_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutDyn::try_new(
            ShapeDyn::new(&[ROWS, COLS]),
            StridesDyn::new(&[COLS.cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeDyn::new(&[tile, tile]);
        bench_with(
            bencher,
            || (view.view(), &chunk),
            |(v, ch)| {
                v.exact_chunks(ch).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16])]
    fn dyn_rank_exact_chunks_planned_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutDyn::try_new(
            ShapeDyn::new(&[ROWS, COLS]),
            StridesDyn::new(&[COLS.cast_signed(), 1]),
        ) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let chunk = ShapeDyn::new(&[tile, tile]);
        bench_with(
            bencher,
            || (view.view(), &chunk),
            |(v, ch)| {
                let planned = v.exact_chunks(ch).plan();
                (&planned).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [4, 8, 16, 32])]
    fn raw_exact_chunks_baseline(bencher: Bencher<'_, '_>, tile: usize) {
        let data = seq_data(ROWS * COLS);
        let slice = data.as_slice();
        bench_with(
            bencher,
            || slice,
            |s| {
                let mut acc = 0_u64;
                for tr in (0..ROWS).step_by(tile) {
                    for tc in (0..COLS).step_by(tile) {
                        for r in 0..tile {
                            let row_base = (tr + r) * COLS + tc;
                            let row = s
                                .get(row_base..row_base + tile)
                                .unwrap_or_else(|| unreachable!());
                            for &x in row {
                                acc = acc.wrapping_add(x);
                            }
                        }
                    }
                }
                acc
            },
        );
    }
}

// ============================================================================
// 5. Tiling: windows across window sizes (many tiny tiles!)
// ============================================================================
mod tiles_windows {
    use super::{
        ArrayView, Bencher, IntoNdIter, NdIter, ShapeN, StridedLayoutN, bench_with, seq_data,
    };

    const ROWS: usize = 64;
    const COLS: usize = 64;

    #[divan::bench(args = [3, 5, 8])]
    fn row_major_windows_unord_nested_fold(bencher: Bencher<'_, '_>, win: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let w = ShapeN::new([win, win]);
        bench_with(
            bencher,
            || (view, w),
            |(v, ws)| {
                v.windows(&ws).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [3, 5, 8])]
    fn row_major_windows_planned_unord_nested_fold(bencher: Bencher<'_, '_>, win: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        let w = ShapeN::new([win, win]);
        bench_with(
            bencher,
            || (view, w),
            |(v, ws)| {
                let planned = v.windows(&ws).plan();
                (&planned).into_iter_unord().fold(0_u64, |acc, t| {
                    acc.wrapping_add(t.into_iter_unord().fold(0_u64, |a, &x| a.wrapping_add(x)))
                })
            },
        );
    }

    #[divan::bench(args = [3, 5, 8])]
    fn raw_windows_baseline(bencher: Bencher<'_, '_>, win: usize) {
        let data = seq_data(ROWS * COLS);
        let slice = data.as_slice();
        bench_with(
            bencher,
            || slice,
            |s| {
                let mut acc = 0_u64;
                for wr in 0..=(ROWS - win) {
                    for wc in 0..=(COLS - win) {
                        for r in 0..win {
                            let row_base = (wr + r) * COLS + wc;
                            let row = s
                                .get(row_base..row_base + win)
                                .unwrap_or_else(|| unreachable!());
                            for &x in row {
                                acc = acc.wrapping_add(x);
                            }
                        }
                    }
                }
                acc
            },
        );
    }
}

// ============================================================================
// 6. Tiling: lanes (1D subarrays along axis 0 and axis 1) & TilesMut
// ============================================================================
mod tiles_lanes_and_mut {
    use super::{
        ArrayView, ArrayViewMut, Bencher, IntoNdIter, NdIter, ShapeN, StridedLayoutN, bench_with,
        seq_data,
    };

    const ROWS: usize = 128;
    const COLS: usize = 128;

    #[divan::bench]
    fn row_major_axis1_lanes_unord_nested_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.axis(1)
                    .lanes()
                    .into_iter_unord()
                    .fold(0_u64, |acc, lane| {
                        acc.wrapping_add(
                            lane.into_iter_unord()
                                .fold(0_u64, |a, &x| a.wrapping_add(x)),
                        )
                    })
            },
        );
    }

    #[divan::bench]
    fn row_major_axis0_lanes_unord_nested_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.axis(0)
                    .lanes()
                    .into_iter_unord()
                    .fold(0_u64, |acc, lane| {
                        acc.wrapping_add(
                            lane.into_iter_unord()
                                .fold(0_u64, |a, &x| a.wrapping_add(x)),
                        )
                    })
            },
        );
    }

    #[divan::bench]
    fn col_major_axis0_lanes_unord_nested_fold(bencher: Bencher<'_, '_>) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.axis(0)
                    .lanes()
                    .into_iter_unord()
                    .fold(0_u64, |acc, lane| {
                        acc.wrapping_add(
                            lane.into_iter_unord()
                                .fold(0_u64, |a, &x| a.wrapping_add(x)),
                        )
                    })
            },
        );
    }

    #[divan::bench]
    fn exact_chunks_mut_8x8_unord_for_each(bencher: Bencher<'_, '_>) {
        let mut data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let chunk = ShapeN::new([8, 8]);
        bench_with(
            bencher,
            || (layout, chunk),
            |(l, ch)| {
                let Some(mut view) = ArrayViewMut::try_from_slice(&mut data, l, 0) else {
                    unreachable!()
                };
                view.exact_chunks_mut(&ch).into_iter_unord().for_each(|t| {
                    t.into_iter_unord().for_each(|x| {
                        *x = x.wrapping_add(1);
                    });
                });
                data.first().copied().unwrap_or_else(|| unreachable!())
            },
        );
    }

    #[divan::bench]
    fn exact_chunks_mut_planned_8x8_unord_for_each(bencher: Bencher<'_, '_>) {
        let mut data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let chunk = ShapeN::new([8, 8]);
        bench_with(
            bencher,
            || (layout, chunk),
            |(l, ch)| {
                let Some(mut view) = ArrayViewMut::try_from_slice(&mut data, l, 0) else {
                    unreachable!()
                };
                let mut planned = view.exact_chunks_mut(&ch).plan();
                (&mut planned).into_iter_unord().for_each(|t| {
                    t.into_iter_unord().for_each(|x| {
                        *x = x.wrapping_add(1);
                    });
                });
                data.first().copied().unwrap_or_else(|| unreachable!())
            },
        );
    }

    #[divan::bench(args = [4, 16])]
    fn row_major_axis_chunks_unord_nested_fold(bencher: Bencher<'_, '_>, chunk_len: usize) {
        let data = seq_data(ROWS * COLS);
        let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
            unreachable!()
        };
        let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
            unreachable!()
        };
        bench_with(
            bencher,
            || view,
            |v| {
                v.axis(0).chunks(chunk_len).fold(0_u64, |acc, chunk| {
                    acc.wrapping_add(
                        chunk
                            .into_iter_unord()
                            .fold(0_u64, |a, &x| a.wrapping_add(x)),
                    )
                })
            },
        );
    }
}
