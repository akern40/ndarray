use divan::Bencher;
use nd_core::{ArrayView, ArrayViewMut};
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{AxisRange, InBounds, Order, ShapeDyn, ShapeN};
use nd_strided::{StridedLayoutDyn, StridedLayoutN};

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

macro_rules! whole_arrays {
    ($($name:ident: $shape:expr;)*) => {$(
        mod $name {
            use super::{
                ArrayView, Bencher, IntoNdIter, NdIter, Order, ShapeDyn, ShapeN, StridedLayoutDyn,
                StridedLayoutN, bench_with, seq_data,
            };

            #[divan::bench]
            fn const_unord_fold(bencher: Bencher<'_, '_>) {
                let data = seq_data($shape.iter().product());
                let Some(layout) = StridedLayoutN::row_major(ShapeN::new($shape)) else {
                    unreachable!()
                };
                let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
                    unreachable!()
                };
                bench_with(
                    bencher,
                    || view,
                    |v| v.into_iter_unord().fold(0_u64, |acc, &x| acc.wrapping_add(x)),
                );
            }

            #[divan::bench]
            fn const_ord_fold(bencher: Bencher<'_, '_>) {
                let data = seq_data($shape.iter().product());
                let Some(layout) = StridedLayoutN::row_major(ShapeN::new($shape)) else {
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
            fn dyn_unord_fold(bencher: Bencher<'_, '_>) {
                let data = seq_data($shape.iter().product());
                let Some(layout) = StridedLayoutDyn::row_major(ShapeDyn::new(&$shape)) else {
                    unreachable!()
                };
                let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
                    unreachable!()
                };
                bench_with(
                    bencher,
                    || view.clone(),
                    |v| v.into_iter_unord().fold(0_u64, |acc, &x| acc.wrapping_add(x)),
                );
            }
        }
    )*};
}

whole_arrays! {
    rank1_len1: [1];
    rank1_len4: [4];
    rank1_len16: [16];
    rank2_len1: [1, 1];
    rank2_len4: [2, 2];
    rank2_len16: [4, 4];
    rank3_len8: [2, 2, 2];
    rank3_len16: [2, 2, 4];
    rank4_len1: [1, 1, 1, 1];
    rank4_len16: [2, 2, 2, 2];
}

#[divan::bench(args = [2, 3, 4, 8])]
fn short_lanes_fold(bencher: Bencher<'_, '_>, len: usize) {
    let data = seq_data(256 * len);
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([256, len])) else {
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
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, lane| {
                    lane.into_iter_ord(Order::RowMajor)
                        .fold(acc, |acc, &x| acc.wrapping_add(x))
                })
        },
    );
}

#[divan::bench(args = [2, 3, 4, 8])]
fn short_windows_fold(bencher: Bencher<'_, '_>, len: usize) {
    let data = seq_data(256);
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([256])) else {
        unreachable!()
    };
    let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || view,
        |v| {
            v.windows(&ShapeN::new([len]))
                .into_iter_in(Order::RowMajor)
                .fold(0_u64, |acc, window| {
                    window
                        .into_iter_ord(Order::RowMajor)
                        .fold(acc, |acc, &x| acc.wrapping_add(x))
                })
        },
    );
}

#[divan::bench(args = [2, 3, 4, 8])]
fn short_lanes_mut_for_each(bencher: Bencher<'_, '_>, len: usize) {
    let mut data = seq_data(256 * len);
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([256, len])) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || layout,
        |layout| {
            let Some(mut view) = ArrayViewMut::try_from_slice(&mut data, layout, 0) else {
                unreachable!()
            };
            view.axis_mut(1)
                .lanes()
                .into_iter_in(Order::RowMajor)
                .for_each(|lane| {
                    lane.into_iter_unord().for_each(|x| *x = x.wrapping_add(1));
                });
        },
    );
}

#[divan::bench]
fn index_axis_in_loop(bencher: Bencher<'_, '_>) {
    let data = seq_data(256 * 4);
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([256, 4])) else {
        unreachable!()
    };
    let Some(view) = ArrayView::try_from_slice(&data, layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || view,
        |v| {
            v.axis(0).iter().fold(0_u64, |acc, row| {
                row.into_iter_ord(Order::RowMajor)
                    .fold(acc, |acc, &x| acc.wrapping_add(x))
            })
        },
    );
}

#[divan::bench]
fn slice_axis_in_loop(bencher: Bencher<'_, '_>) {
    let data = seq_data(256 * 4);
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([256, 4])) else {
        unreachable!()
    };
    let slice_at = |layout: StridedLayoutN<2>, start: usize| {
        Some(
            InBounds::unplaced(layout)
                .slice_axis(0, AxisRange::from(start..start + 3))?
                .into_parts(),
        )
    };
    bench_with(
        bencher,
        || layout,
        |layout| {
            (0..253).fold(0_u64, |acc, start| {
                let Some((offset, rows)) = slice_at(layout, start) else {
                    unreachable!()
                };
                let Some(view) = ArrayView::try_from_slice(&data, rows, offset.unsigned_abs())
                else {
                    unreachable!()
                };
                view.into_iter_ord(Order::RowMajor)
                    .fold(acc, |acc, &x| acc.wrapping_add(x))
            })
        },
    );
}
