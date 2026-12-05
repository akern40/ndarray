use divan::Bencher;
use nd_layout::{
    AffineTraversal, Broadcast, BroadcastShape, IndexAxis, InsertAxis, InsertShapeAxis, InvertAxis,
    Layout, MergeAxes, RemoveShapeAxis, ReorderAxes, ReorderShape, Reshape, ResizeAxis, ShapeN,
    SliceAxis, SplitAt, StepAxis, StridedLayout, StridedLayoutN, StridesN,
};
#[cfg(feature = "alloc")]
use nd_layout::{ShapeDyn, StridedLayoutDyn, StridesDyn};

const SHAPE_4D: [usize; 4] = [8, 16, 32, 64];
const STRIDES_4D: [isize; 4] = [32_768, 2048, 64, 1];
const PERM_4D: [usize; 4] = [2, 0, 3, 1];
const INDEX_4D: [usize; 4] = [5, 11, 23, 41];

fn fixed_layout_4d() -> StridedLayout<ShapeN<4>, StridesN<4>> {
    let Some(layout) = StridedLayout::try_new(ShapeN::new(SHAPE_4D), StridesN::new(STRIDES_4D))
    else {
        unreachable!()
    };
    layout
}

#[cfg(feature = "alloc")]
fn dyn_layout_4d() -> StridedLayout<ShapeDyn, StridesDyn> {
    let Some(layout) =
        StridedLayout::try_new(ShapeDyn::new(&SHAPE_4D), StridesDyn::new(&STRIDES_4D))
    else {
        unreachable!()
    };
    layout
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
fn fixed_4d_try_new(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    let strides = StridesN::new(STRIDES_4D);
    bench_with(
        bencher,
        || (shape, strides),
        |(shape, strides)| StridedLayout::try_new(shape, strides),
    );
}

#[divan::bench]
fn fixed_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, INDEX_4D),
        |(layout, index)| layout.offset(&index),
    );
}

#[divan::bench]
fn fixed_4d_offset_unchecked(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, INDEX_4D),
        |(layout, index)| layout.offset_unchecked(&index),
    );
}

#[divan::bench]
fn fixed_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(bencher, || layout, |layout| layout.is_unique());
}

#[divan::bench]
fn fixed_4d_is_unique_transposed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d().reverse_axes();
    bench_with(bencher, || layout, |layout| layout.is_unique());
}

#[divan::bench]
fn fixed_4d_reverse_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(bencher, || layout, ReorderAxes::reverse_axes);
}

#[divan::bench]
fn fixed_4d_swap_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 1_usize, 3_usize),
        |(layout, a, b)| layout.swap_axes(a, b),
    );
}

#[divan::bench]
fn fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, PERM_4D),
        |(layout, order)| layout.permute_axes(&order),
    );
}

#[divan::bench]
fn fixed_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize),
        |(layout, axis)| layout.invert_axis(axis),
    );
}

#[divan::bench]
fn fixed_4d_slice_axis_range(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, 4_usize..28),
        |(layout, axis, range)| layout.slice_axis(axis, range),
    );
}

#[divan::bench]
fn fixed_4d_slice_axis_signed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, -28_isize..-4),
        |(layout, axis, range)| layout.slice_axis(axis, range),
    );
}

#[divan::bench]
fn fixed_4d_step_axis_positive(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, 2_isize),
        |(layout, axis, step)| layout.step_axis(axis, step),
    );
}

#[divan::bench]
fn fixed_4d_step_axis_negative(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, -2_isize),
        |(layout, axis, step)| layout.step_axis(axis, step),
    );
}

#[divan::bench]
fn fixed_4d_split_at(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, 16_usize),
        |(layout, axis, mid)| layout.split_at(axis, mid),
    );
}

#[divan::bench]
fn fixed_4d_offsets_fold(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([512, 64, 8, 1]))
    else {
        unreachable!()
    };
    bench_with(
        bencher,
        || layout,
        |layout| layout.offsets().fold(0_isize, isize::wrapping_add),
    );
}

#[divan::bench]
fn fixed_4d_offsets_fold_strided(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([1, 8, 64, 512]))
    else {
        unreachable!()
    };
    bench_with(
        bencher,
        || layout,
        |layout| layout.offsets().fold(0_isize, isize::wrapping_add),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (&layout, INDEX_4D),
        |(layout, index)| layout.offset(&index),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(bencher, || &layout, Layout::is_unique);
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), PERM_4D),
        |(layout, order)| layout.permute_axes(&order),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), 2_usize),
        |(layout, axis)| layout.invert_axis(axis),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_slice_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), 2_usize, -28_isize..-4),
        |(layout, axis, range)| layout.slice_axis(axis, range),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_offsets_fold(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(
        ShapeDyn::new(&[8, 8, 8, 8]),
        StridesDyn::new(&[512, 64, 8, 1]),
    ) else {
        unreachable!()
    };
    bench_with(
        bencher,
        || &layout,
        |layout| layout.offsets().fold(0_isize, isize::wrapping_add),
    );
}

#[divan::bench]
fn fixed_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize, 13_usize),
        |(layout, axis, index)| layout.index_axis(axis, index),
    );
}

#[divan::bench]
fn fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 2_usize),
        |(layout, axis)| layout.insert_axis(axis),
    );
}

#[divan::bench]
fn fixed_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bench_with(
        bencher,
        || (layout, 1_usize, 2_usize),
        |(layout, take, into)| layout.merge_axes(take, into),
    );
}

#[divan::bench]
fn fixed_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([1, 64]), StridesN::new([64, 1])) else {
        unreachable!()
    };
    let target = ShapeN::new([8, 16, 32, 64]);
    bench_with(
        bencher,
        || (layout, target),
        |(layout, target)| layout.broadcast(target),
    );
}

#[divan::bench]
fn fixed_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let target = ShapeN::new([128, 2048]);
    bench_with(
        bencher,
        || (layout, target),
        |(layout, target)| layout.reshape(target),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), 2_usize, 13_usize),
        |(layout, axis, index)| layout.index_axis(axis, index),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), 2_usize),
        |(layout, axis)| layout.insert_axis(axis),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bench_with(
        bencher,
        || (layout.clone(), 1_usize, 2_usize),
        |(layout, take, into)| layout.merge_axes(take, into),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeDyn::new(&[1, 64]), StridesDyn::new(&[64, 1]))
    else {
        unreachable!()
    };
    let target = ShapeDyn::new(&[8, 16, 32, 64]);
    bench_with(
        bencher,
        || (layout.clone(), target.clone()),
        |(layout, target)| layout.broadcast(target),
    );
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let target = ShapeDyn::new(&[128, 2048]);
    bench_with(
        bencher,
        || (layout.clone(), target.clone()),
        |(layout, target)| layout.reshape(target),
    );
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
fn fixed_4d_row_major(bencher: Bencher<'_, '_>) {
    bench_with(bencher, || SHAPE_4D, StridedLayoutN::row_major);
}

#[divan::bench]
fn fixed_4d_col_major(bencher: Bencher<'_, '_>) {
    bench_with(bencher, || SHAPE_4D, StridedLayoutN::col_major);
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_row_major(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bench_with(bencher, || shape.clone(), StridedLayoutDyn::row_major);
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_col_major(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bench_with(bencher, || shape.clone(), StridedLayoutDyn::col_major);
}

#[divan::bench]
fn fixed_4d_affine_plan_unordered(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([4, 8, 16, 32]),
        StridesN::new([-16, 1, -128, 1024]),
    ) else {
        unreachable!()
    };

    bench_with(bencher, || &layout, AffineTraversal::unordered_plan);
}

#[divan::bench]
fn fixed_4d_affine_plan_ordered(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();

    bench_with(bencher, || &layout, AffineTraversal::ordered_plan);
}
