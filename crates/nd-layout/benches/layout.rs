use divan::Bencher;
#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{
    AffineAxis, AffinePlan, BroadcastShape, InsertShapeAxis, Order, RemoveShapeAxis, ReorderShape,
    ResizeAxis, ShapeN,
};

const SHAPE_4D: [usize; 4] = [8, 16, 32, 64];
const PERM_4D: [usize; 4] = [2, 0, 3, 1];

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
fn shape_fixed_4d_resize_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bench_with(
        bencher,
        || (shape, 2_usize, 48_usize),
        |(shape, axis, len)| shape.resize_axis(axis, len),
    );
}

#[divan::bench]
fn shape_fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bench_with(
        bencher,
        || (shape, PERM_4D),
        |(shape, order)| shape.permute_axes(&order),
    );
}

#[divan::bench]
fn shape_fixed_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bench_with(
        bencher,
        || (shape, 2_usize),
        |(shape, axis)| shape.remove_axis(axis),
    );
}

#[divan::bench]
fn shape_fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bench_with(
        bencher,
        || (shape, 2_usize, 12_usize),
        |(shape, axis, len)| shape.insert_axis(axis, len),
    );
}

#[divan::bench]
fn shape_fixed_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeN::new([8, 1, 32, 1]);
    let rhs = ShapeN::new([1, 16, 1, 64]);
    bench_with(
        bencher,
        || (lhs, rhs),
        |(lhs, rhs)| lhs.broadcast_with(&rhs),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bench_with(
        bencher,
        || (shape.clone(), 2_usize),
        |(shape, axis)| shape.remove_axis(axis),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bench_with(
        bencher,
        || (shape.clone(), 2_usize, 12_usize),
        |(shape, axis, len)| shape.insert_axis(axis, len),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_2d_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeDyn::new(&[1, 64]);
    let rhs = ShapeDyn::new(&[8, 16, 32, 1]);
    bench_with(
        bencher,
        || (&lhs, &rhs),
        |(lhs, rhs)| lhs.broadcast_with(rhs),
    );
}

#[divan::bench]
fn affine_plan_normalize_unordered_4d(bencher: Bencher<'_, '_>) {
    let axes = [
        AffineAxis::new(4, -16),
        AffineAxis::new(8, 1),
        AffineAxis::new(16, -128),
        AffineAxis::new(32, 1024),
    ];

    bench_with(bencher, || axes, AffinePlan::normalize_unordered);
}

#[divan::bench]
fn affine_plan_normalize_ordered_4d(bencher: Bencher<'_, '_>) {
    let axes = [
        AffineAxis::new(8, 32_768),
        AffineAxis::new(16, 2048),
        AffineAxis::new(32, 64),
        AffineAxis::new(64, 1),
    ];

    bench_with(
        bencher,
        || axes,
        |axes| AffinePlan::normalize_ordered(Order::RowMajor, axes),
    );
}
