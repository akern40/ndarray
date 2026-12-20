use divan::Bencher;
use nd_core::{ArrayView, ArrayViewMut};
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{Order, ShapeN};
use nd_strided::StridedLayoutN;
use nd_zip::Zip;

const ROWS: usize = 128;
const COLS: usize = 128;

fn main() {
    divan::main();
}

#[expect(
    clippy::disallowed_methods,
    reason = "centralized helper that black-boxes benchmark inputs"
)]
fn bench_with<I, O, G, B>(bencher: Bencher<'_, '_>, gen_input: G, mut body: B)
where
    G: FnMut() -> I,
    B: FnMut(I) -> O,
{
    bencher
        .with_inputs(gen_input)
        .bench_local_values(|input| body(divan::black_box(input)));
}

#[divan::bench]
fn zip2_row_major_unord_fold(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n as u64).collect();
    let b: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
        unreachable!()
    };
    let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
        unreachable!()
    };
    let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            Zip::from(va)
                .and(vb)
                .into_iter_unord()
                .fold(0_u64, |acc, (&x, &y)| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn zip2_col_major_unord_indexed_fold(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n as u64).collect();
    let b: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::col_major(ShapeN::new([ROWS, COLS])) else {
        unreachable!()
    };
    let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
        unreachable!()
    };
    let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            Zip::from(va)
                .and(vb)
                .into_iter_unord()
                .indexed()
                .fold(0_u64, |acc, (idx, (&x, &y))| {
                    acc.wrapping_add(x.wrapping_mul(y))
                        .wrapping_add((idx[0] ^ idx[1]) as u64)
                })
        },
    );
}

#[divan::bench]
fn zip2_row_major_ord_indexed_fold(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n as u64).collect();
    let b: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
        unreachable!()
    };
    let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
        unreachable!()
    };
    let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            Zip::from(va)
                .and(vb)
                .into_iter_ord(Order::RowMajor)
                .indexed()
                .fold(0_u64, |acc, (idx, (&x, &y))| {
                    acc.wrapping_add(x.wrapping_mul(y))
                        .wrapping_add((idx[0] ^ idx[1]) as u64)
                })
        },
    );
}

#[divan::bench]
fn zip3_axpy_unord_for_each(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let x: Vec<u64> = (0..n as u64).collect();
    let y: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(5)).collect();
    let mut out = vec![0_u64; n];
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || (layout, &x, &y),
        |(l, x, y)| {
            let Some(vo) = ArrayViewMut::try_from_slice(&mut out, l, 0) else {
                unreachable!()
            };
            let Some(vx) = ArrayView::try_from_slice(x, l, 0) else {
                unreachable!()
            };
            let Some(vy) = ArrayView::try_from_slice(y, l, 0) else {
                unreachable!()
            };
            Zip::from(vo)
                .and(vx)
                .and(vy)
                .into_iter_unord()
                .for_each(|(dst, &a, &b)| {
                    *dst = a.wrapping_mul(2).wrapping_add(b);
                });
            out.first().copied().unwrap_or_else(|| unreachable!())
        },
    );
}

#[divan::bench(args = [4, 8, 16])]
fn zip2_exact_chunks_unord_nested_fold(bencher: Bencher<'_, '_>, tile: usize) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n as u64).collect();
    let b: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([ROWS, COLS])) else {
        unreachable!()
    };
    let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
        unreachable!()
    };
    let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
        unreachable!()
    };
    let chunk = ShapeN::new([tile, tile]);
    bench_with(
        bencher,
        || (va, vb, chunk),
        |(va, vb, ch)| {
            Zip::from(va.exact_chunks(&ch))
                .and(vb.exact_chunks(&ch))
                .into_iter_unord()
                .fold(0_u64, |acc, (ta, tb)| {
                    acc.wrapping_add(
                        Zip::from(ta)
                            .and(tb)
                            .into_iter_unord()
                            .fold(0_u64, |s, (&x, &y)| s.wrapping_add(x.wrapping_mul(y))),
                    )
                })
        },
    );
}
