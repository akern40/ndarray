use divan::Bencher;
use nd_core::ArrayView;
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{Broadcast, Layout, Order, Shape, ShapeN};
use nd_storage::PtrCursor;
use nd_strided::StridedLayoutN;
use nd_zip::Zip;
use ndarray::{ArrayViewD, IxDyn};

use super::bench_with;

#[derive(Clone, Copy, Debug)]
enum Pattern {
    Row,
    Column,
    Outer,
    Rank0,
    Leading,
}

#[derive(Clone, Copy, Debug)]
enum Consumer {
    Fold,
    Zip,
    MapCollect,
}

const PATTERNS: [Pattern; 5] = [
    Pattern::Row,
    Pattern::Column,
    Pattern::Outer,
    Pattern::Rank0,
    Pattern::Leading,
];
const CONSUMERS: [Consumer; 3] = [Consumer::Fold, Consumer::Zip, Consumer::MapCollect];
const SIZES: [usize; 3] = [4, 128, 2048];

fn cases() -> impl Iterator<Item = (Pattern, Consumer, usize)> {
    PATTERNS.into_iter().flat_map(|pattern| {
        CONSUMERS
            .into_iter()
            .flat_map(move |consumer| SIZES.into_iter().map(move |n| (pattern, consumer, n)))
    })
}

struct Inputs {
    pattern: Pattern,
    shape: Vec<usize>,
    row: Vec<u64>,
    col: Vec<u64>,
    rhs: Vec<u64>,
}

impl Inputs {
    fn new(pattern: Pattern, n: usize) -> Self {
        let shape = if matches!(pattern, Pattern::Leading) {
            vec![2, n, n]
        } else {
            vec![n, n]
        };
        let row = (0..n as u64).map(|i| i % 71 + 2).collect();
        let col = (0..n as u64).map(|i| i % 67 + 3).collect();
        let len = shape.iter().product::<usize>();
        let rhs = (0..len as u64).map(|i| i % 53 + 1).collect();
        Self {
            pattern,
            shape,
            row,
            col,
            rhs,
        }
    }

    fn visit<F>(&self, mut f: F)
    where
        F: FnMut(u64, u64),
    {
        let n = self.row.len();
        for (i, rhs) in self.rhs.chunks_exact(n).enumerate() {
            let j = i % n;
            let col = self.col.get(j).copied().unwrap_or_else(|| unreachable!());
            match self.pattern {
                Pattern::Row | Pattern::Leading => {
                    for (&row, &b) in self.row.iter().zip(rhs) {
                        f(row, b);
                    }
                }
                Pattern::Column => {
                    for &b in rhs {
                        f(col, b);
                    }
                }
                Pattern::Outer => {
                    for (&row, &b) in self.row.iter().zip(rhs) {
                        f(col + row, b);
                    }
                }
                Pattern::Rank0 => {
                    for &b in rhs {
                        f(5, b);
                    }
                }
            }
        }
    }
}

#[derive(Debug, PartialEq)]
enum Output {
    Fold(u64),
    Values(Vec<u64>),
    Ndarray(ndarray::ArrayD<u64>),
}

#[inline]
fn mix(x: u64) -> u64 {
    (x ^ x.rotate_left(13)).wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1
}

#[inline]
fn fold_item(acc: u64, x: u64) -> u64 {
    divan::black_box(acc).wrapping_mul(mix(x))
}

fn raw_operation(input: &Inputs, consumer: Consumer) -> Output {
    match consumer {
        Consumer::Fold => {
            let mut acc = 1;
            input.visit(|x, _| acc = fold_item(acc, x));
            Output::Fold(acc)
        }
        Consumer::Zip => {
            let mut acc = 1;
            input.visit(|x, y| acc = fold_item(acc, x * y));
            Output::Fold(acc)
        }
        Consumer::MapCollect => {
            let mut out = Vec::with_capacity(input.rhs.len());
            input.visit(|x, _| out.push(mix(x)));
            Output::Values(out)
        }
    }
}

fn measure<I, G, F>(bencher: Bencher<'_, '_>, mut inputs: G, operation: F, expected: &Output)
where
    G: FnMut() -> I,
    F: Fn(I) -> Output,
{
    let actual = operation(inputs());
    if let (Output::Ndarray(array), Output::Values(values)) = (&actual, expected) {
        assert!(array.iter().eq(values));
    } else {
        assert_eq!(&actual, expected);
    }
    bench_with(bencher, inputs, operation);
}

type View<'a, L> = ArrayView<'a, PtrCursor<u64>, L>;

fn view<const N: usize>(src: &[u64], shape: ShapeN<N>) -> View<'_, StridedLayoutN<N>> {
    let Some(layout) = StridedLayoutN::row_major(shape) else {
        unreachable!()
    };
    ArrayView::try_from_slice(src, layout, 0).unwrap_or_else(|| unreachable!())
}

fn broadcast<const K: usize, const N: usize>(
    src: &[u64],
    shape: [usize; K],
    dst: ShapeN<N>,
) -> View<'_, StridedLayoutN<N>> {
    view(src, ShapeN::new(shape))
        .broadcast_to(dst)
        .unwrap_or_else(|| unreachable!())
}

fn broadcast_views<const N: usize>(
    input: &Inputs,
    dst: ShapeN<N>,
) -> (
    View<'_, StridedLayoutN<N>>,
    Option<View<'_, StridedLayoutN<N>>>,
) {
    let n = input.row.len();
    match input.pattern {
        Pattern::Row => (broadcast(&input.row, [1, n], dst), None),
        Pattern::Column => (broadcast(&input.col, [n, 1], dst), None),
        Pattern::Outer => (
            broadcast(&input.col, [n, 1], dst),
            Some(broadcast(&input.row, [1, n], dst)),
        ),
        Pattern::Rank0 => {
            let Some(src) = StridedLayoutN::row_major(ShapeN::new([])) else {
                unreachable!()
            };
            let Some(layout) = src.broadcast_to(dst) else {
                unreachable!()
            };
            (
                ArrayView::try_from_slice(&[5], layout, 0).unwrap_or_else(|| unreachable!()),
                None,
            )
        }
        Pattern::Leading => (broadcast(&input.row, [n], dst), None),
    }
}

fn nd_operation<L: Layout>(
    x: View<'_, L>,
    outer: Option<View<'_, L>>,
    rhs: View<'_, L>,
    consumer: Consumer,
) -> Output
where
    for<'a> View<'a, L>: IntoNdIter<Item = &'a u64>,
{
    match (consumer, outer) {
        (Consumer::Fold, None) => {
            Output::Fold(x.into_iter_unord().fold(1, |acc, &x| fold_item(acc, x)))
        }
        (Consumer::Fold, Some(y)) => Output::Fold(
            Zip::from(x)
                .and(y)
                .iter_unord()
                .fold(1, |acc, &x, &y| fold_item(acc, x + y)),
        ),
        (Consumer::Zip, None) => Output::Fold(
            Zip::from(x)
                .and(rhs)
                .iter_unord()
                .fold(1, |acc, &x, &b| fold_item(acc, x * b)),
        ),
        (Consumer::Zip, Some(y)) => Output::Fold(
            Zip::from(x)
                .and(y)
                .and(rhs)
                .iter_unord()
                .fold(1, |acc, &x, &y, &b| fold_item(acc, (x + y) * b)),
        ),
        (Consumer::MapCollect, None) => {
            let out = Vec::with_capacity(x.layout().shape().size().unwrap_or(0));
            let out = x.into_iter_ord(Order::RowMajor).fold(out, |mut out, &x| {
                out.push(mix(x));
                out
            });
            Output::Values(out)
        }
        (Consumer::MapCollect, Some(y)) => {
            let mut out = Vec::with_capacity(x.layout().shape().size().unwrap_or(0));
            Zip::from(x)
                .and(y)
                .iter_ord(Order::RowMajor)
                .for_each(|&x, &y| out.push(mix(x + y)));
            Output::Values(out)
        }
    }
}

fn ndarray_view<'a>(src: &'a [u64], shape: &[usize]) -> ArrayViewD<'a, u64> {
    ArrayViewD::from_shape(IxDyn(shape), src).unwrap_or_else(|_| unreachable!())
}

fn upstream_operation(
    x: ArrayViewD<'_, u64>,
    outer: Option<ArrayViewD<'_, u64>>,
    rhs: ArrayViewD<'_, u64>,
    consumer: Consumer,
) -> Output {
    match (consumer, outer) {
        (Consumer::Fold, None) => Output::Fold(x.iter().fold(1, |acc, &x| fold_item(acc, x))),
        (Consumer::Fold, Some(y)) => Output::Fold(
            ndarray::Zip::from(x)
                .and(y)
                .fold(1, |acc, &x, &y| fold_item(acc, x + y)),
        ),
        (Consumer::Zip, None) => Output::Fold(
            ndarray::Zip::from(x)
                .and(rhs)
                .fold(1, |acc, &x, &b| fold_item(acc, x * b)),
        ),
        (Consumer::Zip, Some(y)) => Output::Fold(
            ndarray::Zip::from(x)
                .and(y)
                .and(rhs)
                .fold(1, |acc, &x, &y, &b| fold_item(acc, (x + y) * b)),
        ),
        (Consumer::MapCollect, None) => {
            Output::Ndarray(ndarray::Zip::from(x).map_collect(|&x| mix(x)))
        }
        (Consumer::MapCollect, Some(y)) => Output::Ndarray(
            ndarray::Zip::from(x)
                .and(y)
                .map_collect(|&x, &y| mix(x + y)),
        ),
    }
}

fn with_rank<F2, F3>(inputs: &Inputs, rank2: F2, rank3: F3)
where
    F2: FnOnce(ShapeN<2>),
    F3: FnOnce(ShapeN<3>),
{
    match *inputs.shape.as_slice() {
        [m, n] => rank2(ShapeN::new([m, n])),
        [k, m, n] => rank3(ShapeN::new([k, m, n])),
        _ => unreachable!(),
    }
}

#[divan::bench(args = cases())]
fn raw(bencher: Bencher<'_, '_>, (pattern, consumer, n): (Pattern, Consumer, usize)) {
    let input = Inputs::new(pattern, n);
    let expected = raw_operation(&input, consumer);
    measure(
        bencher,
        || &input,
        |input| raw_operation(input, consumer),
        &expected,
    );
}

#[divan::bench(args = cases())]
fn upstream(bencher: Bencher<'_, '_>, (pattern, consumer, n): (Pattern, Consumer, usize)) {
    let input = Inputs::new(pattern, n);
    let expected = raw_operation(&input, consumer);
    let target = IxDyn(&input.shape);
    let src = match pattern {
        Pattern::Row => ndarray_view(&input.row, &[1, n]),
        Pattern::Column | Pattern::Outer => ndarray_view(&input.col, &[n, 1]),
        Pattern::Rank0 => ndarray_view(&[5], &[]),
        Pattern::Leading => ndarray_view(&input.row, &[n]),
    };
    let outer = ndarray_view(&input.row, &[1, n]);
    let x = src
        .broadcast(target.clone())
        .unwrap_or_else(|| unreachable!());
    let outer = if matches!(pattern, Pattern::Outer) {
        outer.broadcast(target)
    } else {
        None
    };
    let rhs = ndarray_view(&input.rhs, &input.shape);
    measure(
        bencher,
        || (x.clone(), outer.clone(), rhs.clone()),
        |(x, outer, rhs)| upstream_operation(x, outer, rhs, consumer),
        &expected,
    );
}

fn measure_fixed<const N: usize>(
    bencher: Bencher<'_, '_>,
    input: &Inputs,
    shape: ShapeN<N>,
    consumer: Consumer,
    expected: &Output,
) {
    let (x, outer) = broadcast_views(input, shape);
    let rhs = view(&input.rhs, shape);
    measure(
        bencher,
        || (x, outer, rhs),
        |(x, outer, rhs)| nd_operation(x, outer, rhs, consumer),
        expected,
    );
}

#[divan::bench(args = cases())]
fn fixed(bencher: Bencher<'_, '_>, (pattern, consumer, n): (Pattern, Consumer, usize)) {
    let input = Inputs::new(pattern, n);
    let expected = raw_operation(&input, consumer);
    let case = core::cell::Cell::new(Some(bencher));
    let take = || case.take().unwrap_or_else(|| unreachable!());
    with_rank(
        &input,
        |shape| measure_fixed(take(), &input, shape, consumer, &expected),
        |shape| measure_fixed(take(), &input, shape, consumer, &expected),
    );
}

#[divan::bench(args = cases())]
fn dynamic(bencher: Bencher<'_, '_>, (pattern, consumer, n): (Pattern, Consumer, usize)) {
    let input = Inputs::new(pattern, n);
    let expected = raw_operation(&input, consumer);
    let shape = nd_layout::ShapeDyn::new(&input.shape);
    let to_dyn =
        |data, layout| ArrayView::try_from_slice(data, layout, 0).unwrap_or_else(|| unreachable!());
    let broadcast = |data: &[u64], src| {
        view(data, src)
            .into_parts()
            .1
            .into_dyn()
            .broadcast_to(shape.clone())
    };
    let (data, layout) = match pattern {
        Pattern::Row => (
            input.row.as_slice(),
            broadcast(&input.row, ShapeN::new([1, n])),
        ),
        Pattern::Column | Pattern::Outer => (
            input.col.as_slice(),
            broadcast(&input.col, ShapeN::new([n, 1])),
        ),
        Pattern::Rank0 => {
            let layout =
                StridedLayoutN::row_major(ShapeN::new([])).unwrap_or_else(|| unreachable!());
            (&[5][..], layout.into_dyn().broadcast_to(shape.clone()))
        }
        Pattern::Leading => {
            let layout =
                StridedLayoutN::row_major(ShapeN::new([n])).unwrap_or_else(|| unreachable!());
            (
                &input.row[..],
                layout.into_dyn().broadcast_to(shape.clone()),
            )
        }
    };
    let x = to_dyn(data, layout.unwrap_or_else(|| unreachable!()));
    let outer = if matches!(pattern, Pattern::Outer) {
        broadcast(&input.row, ShapeN::new([1, n])).map(|layout| to_dyn(&input.row, layout))
    } else {
        None
    };
    let Some(rhs_layout) = nd_strided::StridedLayoutDyn::row_major(shape) else {
        unreachable!()
    };
    let rhs = to_dyn(&input.rhs, rhs_layout);
    measure(
        bencher,
        || (x.clone(), outer.clone(), rhs.clone()),
        |(x, outer, rhs)| nd_operation(x, outer, rhs, consumer),
        &expected,
    );
}

fn measure_dense<const N: usize>(
    bencher: Bencher<'_, '_>,
    input: &Inputs,
    shape: ShapeN<N>,
    consumer: Consumer,
    expected: &Output,
) {
    let mut data = Vec::with_capacity(input.rhs.len());
    input.visit(|x, _| data.push(x));
    let x = view(&data, shape);
    let rhs = view(&input.rhs, shape);
    measure(
        bencher,
        || (x, rhs),
        |(x, rhs)| nd_operation(x, None, rhs, consumer),
        expected,
    );
}

#[divan::bench(args = cases())]
fn dense(bencher: Bencher<'_, '_>, (pattern, consumer, n): (Pattern, Consumer, usize)) {
    let input = Inputs::new(pattern, n);
    let expected = raw_operation(&input, consumer);
    let case = core::cell::Cell::new(Some(bencher));
    let take = || case.take().unwrap_or_else(|| unreachable!());
    with_rank(
        &input,
        |shape| measure_dense(take(), &input, shape, consumer, &expected),
        |shape| measure_dense(take(), &input, shape, consumer, &expected),
    );
}
