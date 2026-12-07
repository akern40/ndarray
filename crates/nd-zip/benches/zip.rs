use divan::Bencher;
use nd_core::{ArrayView, ArrayViewMut};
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
fn zip2_contiguous_dot_product(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let b: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::contiguous(ShapeN::new([ROWS, COLS]), Order::RowMajor)
    else {
        unreachable!()
    };

    bench_with(
        bencher,
        || {
            let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
                unreachable!()
            };
            let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
                unreachable!()
            };
            (va, vb)
        },
        |(va, vb)| {
            let Ok(zip) = Zip::try_from(va).and_then(|z| z.try_and(vb)) else {
                return 0_u64;
            };
            zip.fold(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
                .unwrap_or(0)
        },
    );
}

#[divan::bench]
fn zip3_contiguous_axpy(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let x: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let y: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(5)).collect();
    let mut out = vec![0_u64; n];
    let Some(layout) = StridedLayoutN::contiguous(ShapeN::new([ROWS, COLS]), Order::RowMajor)
    else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (layout, &x, &y),
        |(layout, x, y)| {
            let Some(vo) = ArrayViewMut::try_from_slice(&mut out, layout, 0) else {
                return 0_u64;
            };
            let Some(vx) = ArrayView::try_from_slice(x, layout, 0) else {
                return 0_u64;
            };
            let Some(vy) = ArrayView::try_from_slice(y, layout, 0) else {
                return 0_u64;
            };
            if let Ok(zip) = Zip::try_from(vo)
                .and_then(|z| z.try_and(vx))
                .and_then(|z| z.try_and(vy))
            {
                let _ = zip.for_each(|dst, &a, &b| {
                    *dst = a.wrapping_mul(2).wrapping_add(b);
                });
            }
            out.first().copied().unwrap_or(0)
        },
    );
}

#[divan::bench]
fn ndarray_zip2_contiguous_dot_product(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let b: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(3) + 1).collect();
    let Ok(va) = ndarray::ArrayView2::from_shape((ROWS, COLS), &a) else {
        unreachable!()
    };
    let Ok(vb) = ndarray::ArrayView2::from_shape((ROWS, COLS), &b) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            ndarray::Zip::from(&va)
                .and(&vb)
                .fold(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y)))
        },
    );
}

#[divan::bench]
fn ndarray_zip3_contiguous_axpy(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let x: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let y: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(5)).collect();
    let mut out = vec![0_u64; n];
    let Ok(vx) = ndarray::ArrayView2::from_shape((ROWS, COLS), &x) else {
        unreachable!()
    };
    let Ok(vy) = ndarray::ArrayView2::from_shape((ROWS, COLS), &y) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (vx, vy),
        |(vx, vy)| {
            let Ok(mut vo) = ndarray::ArrayViewMut2::from_shape((ROWS, COLS), &mut out) else {
                return 0_u64;
            };
            ndarray::Zip::from(&mut vo)
                .and(&vx)
                .and(&vy)
                .for_each(|dst, &a, &b| {
                    *dst = a.wrapping_mul(2).wrapping_add(b);
                });
            out.first().copied().unwrap_or(0)
        },
    );
}

#[divan::bench]
fn zip_indices_contiguous_fold(bencher: Bencher<'_, '_>) {
    use nd_layout::Indices;

    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let Some(layout) = StridedLayoutN::contiguous(ShapeN::new([ROWS, COLS]), Order::RowMajor)
    else {
        unreachable!()
    };

    bench_with(
        bencher,
        || {
            let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
                unreachable!()
            };
            va
        },
        |va| {
            let Ok(zip) =
                Zip::try_from(Indices::new(ShapeN::new([ROWS, COLS]))).and_then(|z| z.try_and(va))
            else {
                return 0_u64;
            };
            zip.fold(0_u64, |acc, [r, c], &x| {
                acc.wrapping_add(x.wrapping_add((r + c) as u64))
            })
            .unwrap_or(0)
        },
    );
}

#[divan::bench]
fn ndarray_zip_indices_contiguous_fold(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let Ok(va) = ndarray::ArrayView2::from_shape((ROWS, COLS), &a) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || va,
        |va| {
            ndarray::Zip::indexed(&va).fold(0_u64, |acc, (r, c), &x| {
                acc.wrapping_add(x.wrapping_add((r + c) as u64))
            })
        },
    );
}

#[divan::bench]
fn zip_exact_chunks_fold_dot(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let b: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(3) + 1).collect();
    let Some(layout) = StridedLayoutN::contiguous(ShapeN::new([ROWS, COLS]), Order::RowMajor)
    else {
        unreachable!()
    };

    bench_with(
        bencher,
        || {
            let Some(va) = ArrayView::try_from_slice(&a, layout, 0) else {
                unreachable!()
            };
            let Some(vb) = ArrayView::try_from_slice(&b, layout, 0) else {
                unreachable!()
            };
            (va, vb)
        },
        |(va, vb)| {
            let Some(ca) = va.exact_chunks(&ShapeN::new([8, 8])) else {
                return 0_u64;
            };
            let Some(cb) = vb.exact_chunks(&ShapeN::new([8, 8])) else {
                return 0_u64;
            };
            let Ok(zip) = Zip::try_from(ca).and_then(|z| z.try_and(cb)) else {
                return 0_u64;
            };
            zip.fold(0_u64, |acc, chunk_a, chunk_b| {
                let inner = Zip::try_from(chunk_a)
                    .and_then(|z| z.try_and(chunk_b))
                    .and_then(|z| z.fold(0_u64, |s, &x, &y| s.wrapping_add(x.wrapping_mul(y))))
                    .unwrap_or(0);
                acc.wrapping_add(inner)
            })
            .unwrap_or(0)
        },
    );
}

#[divan::bench]
fn ndarray_zip_exact_chunks_fold_dot(bencher: Bencher<'_, '_>) {
    let n = ROWS * COLS;
    let a: Vec<u64> = (0..n).map(|i| i as u64 + 1).collect();
    let b: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(3) + 1).collect();
    let Ok(va) = ndarray::ArrayView2::from_shape((ROWS, COLS), &a) else {
        unreachable!()
    };
    let Ok(vb) = ndarray::ArrayView2::from_shape((ROWS, COLS), &b) else {
        unreachable!()
    };

    bench_with(
        bencher,
        || (va, vb),
        |(va, vb)| {
            ndarray::Zip::from(va.exact_chunks((8, 8)))
                .and(vb.exact_chunks((8, 8)))
                .fold(0_u64, |acc, chunk_a, chunk_b| {
                    let inner = ndarray::Zip::from(&chunk_a)
                        .and(&chunk_b)
                        .fold(0_u64, |s, &x, &y| s.wrapping_add(x.wrapping_mul(y)));
                    acc.wrapping_add(inner)
                })
        },
    );
}
