use core::array;

use divan::Bencher;
use nd_layout::{Broadcast, CoBroadcast, CoBroadcastTo, ShapeDyn, ShapeN};
use nd_strided::StridedLayoutN;
use ndarray::{ArrayViewD, IxDyn};

#[path = "broadcast/traversal.rs"]
mod traversal;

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

macro_rules! bench_ranks {
    ($name:ident, $body:ident) => {
        #[divan::bench(args = [1, 4, 12])]
        fn $name(bencher: Bencher<'_, '_>, rank: usize) {
            match rank {
                1 => $body::<1>(bencher),
                4 => $body::<4>(bencher),
                12 => $body::<12>(bencher),
                _ => unreachable!(),
            }
        }
    };
}

mod shapes {
    use super::{Bencher, CoBroadcast, CoBroadcastTo, ShapeDyn, ShapeN, array, bench_with};

    fn inputs<const N: usize>() -> ([usize; N], [usize; N], [usize; N]) {
        let lhs = array::from_fn(|axis| if axis % 2 == 0 { 1 } else { 3 });
        let rhs = array::from_fn(|axis| if axis % 2 == 0 { 2 } else { 1 });
        let out = array::from_fn(|axis| if axis % 2 == 0 { 2 } else { 3 });
        (lhs, rhs, out)
    }

    fn join<const N: usize>(lhs: &[usize; N], rhs: &[usize; N]) -> Option<[usize; N]> {
        let mut out = [1; N];
        for ((dst, &a), &b) in out.iter_mut().zip(lhs).zip(rhs) {
            *dst = if a == 1 {
                b
            } else if b == 1 || a == b {
                a
            } else {
                return None;
            };
        }
        Some(out)
    }

    bench_ranks!(raw, raw_at);

    fn raw_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (lhs, rhs, out) = inputs::<N>();
        assert_eq!(join(&lhs, &rhs), Some(out));
        bench_with(bencher, || (&lhs, &rhs), |(a, b)| join(a, b));
    }

    bench_ranks!(fixed, fixed_at);

    fn fixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (lhs, rhs, out) = inputs::<N>();
        let (lhs, rhs) = (ShapeN::new(lhs), ShapeN::new(rhs));
        assert_eq!(lhs.co_broadcast(&rhs), Some(ShapeN::new(out)));
        bench_with(bencher, || (&lhs, &rhs), |(a, b)| a.co_broadcast(b));
    }

    bench_ranks!(mixed, mixed_at);

    fn mixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (lhs, rhs, out) = inputs::<N>();
        let (lhs, rhs) = (ShapeN::new(lhs), ShapeDyn::new(&rhs));
        assert_eq!(lhs.co_broadcast(&rhs), Some(ShapeDyn::new(&out)));
        bench_with(bencher, || (&lhs, &rhs), |(a, b)| a.co_broadcast(b));
    }

    bench_ranks!(explicit_fixed, explicit_fixed_at);

    fn explicit_fixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (lhs, _, _) = inputs::<N>();
        let (lhs, rhs) = (ShapeN::new(lhs), ShapeN::new([3]));
        let mut out = *lhs.as_array();
        *out.last_mut().unwrap_or_else(|| unreachable!()) = 3;
        assert_eq!(lhs.co_broadcast_to(&rhs), Some(ShapeN::new(out)));
        bench_with(
            bencher,
            || (&lhs, &rhs),
            |(a, b)| a.co_broadcast_to::<ShapeN<N>>(b),
        );
    }
}

mod layouts {
    use super::{ArrayViewD, Bencher, Broadcast, IxDyn, ShapeN, StridedLayoutN, bench_with};

    fn input<const N: usize>() -> (ShapeN<N>, ShapeN<N>) {
        (ShapeN::new([1; N]), ShapeN::new([2; N]))
    }

    bench_ranks!(fixed, fixed_at);

    fn fixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (src, dst) = input::<N>();
        let Some(layout) = StridedLayoutN::row_major(src) else {
            unreachable!()
        };
        let expected = StridedLayoutN::try_new(dst, nd_strided::StridesN::new([0; N]));
        assert_eq!(layout.broadcast_to(dst), expected);
        bench_with(
            bencher,
            || (layout, dst),
            |(layout, dst)| layout.broadcast_to(dst),
        );
    }

    bench_ranks!(mixed, mixed_at);

    fn mixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (src, dst) = input::<N>();
        let Some(layout) = StridedLayoutN::row_major(src) else {
            unreachable!()
        };
        let expected = StridedLayoutN::try_new(dst, nd_strided::StridesN::new([0; N]));
        let dst = dst.into_dyn();
        assert_eq!(
            layout.broadcast_to(dst.clone()),
            expected.map(StridedLayoutN::into_dyn)
        );
        bench_with(
            bencher,
            || (layout, dst.clone()),
            |(layout, dst)| layout.broadcast_to(dst),
        );
    }

    bench_ranks!(dynamic_to_fixed, dynamic_to_fixed_at);

    fn dynamic_to_fixed_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (src, dst) = input::<N>();
        let Some(layout) = StridedLayoutN::row_major(src) else {
            unreachable!()
        };
        let layout = layout.into_dyn();
        let expected = StridedLayoutN::try_new(dst, nd_strided::StridesN::new([0; N]));
        assert_eq!(layout.clone().broadcast_to(dst), expected);
        bench_with(
            bencher,
            || (layout.clone(), dst),
            |(layout, dst)| layout.broadcast_to(dst),
        );
    }

    bench_ranks!(ndarray, ndarray_at);

    fn ndarray_at<const N: usize>(bencher: Bencher<'_, '_>) {
        let (src, dst) = input::<N>();
        let Ok(view) = ArrayViewD::from_shape(IxDyn(src.as_array()), &[3_u64]) else {
            unreachable!()
        };
        let shape = IxDyn(dst.as_array());
        assert!(
            view.broadcast(shape.clone())
                .is_some_and(|out| out.strides() == [0; N])
        );
        bench_with(
            bencher,
            || (&view, shape.clone()),
            |(view, shape)| view.broadcast(shape),
        );
    }
}
