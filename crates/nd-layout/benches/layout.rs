use divan::Bencher;
use nd_layout::{
    Broadcast, BroadcastShape, IndexAxis, InsertAxis, InsertShapeAxis, InvertAxis, Layout,
    MergeAxes, RemoveShapeAxis, ReorderAxes, ReorderShape, Reshape, ResizeAxis, ShapeN, SliceAxis,
    SplitAt, StepAxis, StridedLayout, StridesN,
};
#[cfg(feature = "alloc")]
use nd_layout::{ShapeDyn, StridesDyn};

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

#[divan::bench]
fn fixed_4d_try_new(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    let strides = StridesN::new(STRIDES_4D);
    bencher
        .with_inputs(|| (shape, strides))
        .bench_local_values(|(shape, strides)| StridedLayout::try_new(shape, strides));
}

#[divan::bench]
fn fixed_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, INDEX_4D))
        .bench_local_values(|(layout, index)| layout.offset(&index));
}

#[divan::bench]
fn fixed_4d_offset_unchecked(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, INDEX_4D))
        .bench_local_values(|(layout, index)| layout.offset_unchecked(&index));
}

#[divan::bench]
fn fixed_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| layout)
        .bench_local_values(|layout| layout.is_unique());
}

#[divan::bench]
fn fixed_4d_is_unique_transposed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d().reverse_axes();
    bencher
        .with_inputs(|| layout)
        .bench_local_values(|layout| layout.is_unique());
}

#[divan::bench]
fn fixed_4d_reverse_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| layout)
        .bench_local_values(ReorderAxes::reverse_axes);
}

#[divan::bench]
fn fixed_4d_swap_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 1_usize, 3_usize))
        .bench_local_values(|(layout, a, b)| layout.swap_axes(a, b));
}

#[divan::bench]
fn fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, PERM_4D))
        .bench_local_values(|(layout, order)| layout.permute_axes(&order));
}

#[divan::bench]
fn fixed_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize))
        .bench_local_values(|(layout, axis)| layout.invert_axis(axis));
}

#[divan::bench]
fn fixed_4d_slice_axis_range(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, 4_usize..28))
        .bench_local_values(|(layout, axis, range)| layout.slice_axis(axis, range));
}

#[divan::bench]
fn fixed_4d_slice_axis_signed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, -28_isize..-4))
        .bench_local_values(|(layout, axis, range)| layout.slice_axis(axis, range));
}

#[divan::bench]
fn fixed_4d_step_axis_positive(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, 2_isize))
        .bench_local_values(|(layout, axis, step)| layout.step_axis(axis, step));
}

#[divan::bench]
fn fixed_4d_step_axis_negative(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, -2_isize))
        .bench_local_values(|(layout, axis, step)| layout.step_axis(axis, step));
}

#[divan::bench]
fn fixed_4d_split_at(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, 16_usize))
        .bench_local_values(|(layout, axis, mid)| layout.split_at(axis, mid));
}

#[divan::bench]
fn fixed_4d_offsets_fold(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([512, 64, 8, 1]))
    else {
        unreachable!()
    };
    bencher
        .with_inputs(|| layout)
        .bench_local_values(|layout| layout.offsets().fold(0_isize, isize::wrapping_add));
}

#[divan::bench]
fn fixed_4d_offsets_fold_strided(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([1, 8, 64, 512]))
    else {
        unreachable!()
    };
    bencher
        .with_inputs(|| layout)
        .bench_local_values(|layout| layout.offsets().fold(0_isize, isize::wrapping_add));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (&layout, INDEX_4D))
        .bench_local_values(|(layout, index)| layout.offset(&index));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| &layout)
        .bench_local_values(Layout::is_unique);
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), PERM_4D))
        .bench_local_values(|(layout, order)| layout.permute_axes(&order));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), 2_usize))
        .bench_local_values(|(layout, axis)| layout.invert_axis(axis));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_slice_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), 2_usize, -28_isize..-4))
        .bench_local_values(|(layout, axis, range)| layout.slice_axis(axis, range));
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
    bencher
        .with_inputs(|| &layout)
        .bench_local_values(|layout| layout.offsets().fold(0_isize, isize::wrapping_add));
}

#[divan::bench]
fn fixed_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize, 13_usize))
        .bench_local_values(|(layout, axis, index)| layout.index_axis(axis, index));
}

#[divan::bench]
fn fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 2_usize))
        .bench_local_values(|(layout, axis)| layout.insert_axis(axis));
}

#[divan::bench]
fn fixed_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher
        .with_inputs(|| (layout, 1_usize, 2_usize))
        .bench_local_values(|(layout, take, into)| layout.merge_axes(take, into));
}

#[divan::bench]
fn fixed_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([1, 64]), StridesN::new([64, 1])) else {
        unreachable!()
    };
    let target = ShapeN::new([8, 16, 32, 64]);
    bencher
        .with_inputs(|| (layout, target))
        .bench_local_values(|(layout, target)| layout.broadcast(target));
}

#[divan::bench]
fn fixed_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let target = ShapeN::new([128, 2048]);
    bencher
        .with_inputs(|| (layout, target))
        .bench_local_values(|(layout, target)| layout.reshape(target));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), 2_usize, 13_usize))
        .bench_local_values(|(layout, axis, index)| layout.index_axis(axis, index));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), 2_usize))
        .bench_local_values(|(layout, axis)| layout.insert_axis(axis));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher
        .with_inputs(|| (layout.clone(), 1_usize, 2_usize))
        .bench_local_values(|(layout, take, into)| layout.merge_axes(take, into));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeDyn::new(&[1, 64]), StridesDyn::new(&[64, 1]))
    else {
        unreachable!()
    };
    let target = ShapeDyn::new(&[8, 16, 32, 64]);
    bencher
        .with_inputs(|| (layout.clone(), target.clone()))
        .bench_local_values(|(layout, target)| layout.broadcast(target));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let target = ShapeDyn::new(&[128, 2048]);
    bencher
        .with_inputs(|| (layout.clone(), target.clone()))
        .bench_local_values(|(layout, target)| layout.reshape(target));
}

#[divan::bench]
fn shape_fixed_4d_resize_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher
        .with_inputs(|| (shape, 2_usize, 48_usize))
        .bench_local_values(|(shape, axis, len)| shape.resize_axis(axis, len));
}

#[divan::bench]
fn shape_fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher
        .with_inputs(|| (shape, PERM_4D))
        .bench_local_values(|(shape, order)| shape.permute_axes(&order));
}

#[divan::bench]
fn shape_fixed_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher
        .with_inputs(|| (shape, 2_usize))
        .bench_local_values(|(shape, axis)| shape.remove_axis(axis));
}

#[divan::bench]
fn shape_fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher
        .with_inputs(|| (shape, 2_usize, 12_usize))
        .bench_local_values(|(shape, axis, len)| shape.insert_axis(axis, len));
}

#[divan::bench]
fn shape_fixed_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeN::new([8, 1, 32, 1]);
    let rhs = ShapeN::new([1, 16, 1, 64]);
    bencher
        .with_inputs(|| (lhs, rhs))
        .bench_local_values(|(lhs, rhs)| lhs.broadcast_with(&rhs));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bencher
        .with_inputs(|| (shape.clone(), 2_usize))
        .bench_local_values(|(shape, axis)| shape.remove_axis(axis));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bencher
        .with_inputs(|| (shape.clone(), 2_usize, 12_usize))
        .bench_local_values(|(shape, axis, len)| shape.insert_axis(axis, len));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_2d_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeDyn::new(&[1, 64]);
    let rhs = ShapeDyn::new(&[8, 16, 32, 1]);
    bencher
        .with_inputs(|| (&lhs, &rhs))
        .bench_local_values(|(lhs, rhs)| lhs.broadcast_with(rhs));
}
