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
    bencher.bench_local(|| {
        divan::black_box(StridedLayout::try_new(
            divan::black_box(shape),
            divan::black_box(strides),
        ))
    });
}

#[divan::bench]
fn fixed_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let index = INDEX_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(&layout).offset(&divan::black_box(index)))
    });
}

#[divan::bench]
fn fixed_4d_offset_unchecked(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let index = INDEX_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(&layout).offset_unchecked(&divan::black_box(index)))
    });
}

#[divan::bench]
fn fixed_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| divan::black_box(divan::black_box(&layout).is_unique()));
}

#[divan::bench]
fn fixed_4d_is_unique_transposed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d().reverse_axes();
    bencher.bench_local(|| divan::black_box(divan::black_box(&layout).is_unique()));
}

#[divan::bench]
fn fixed_4d_reverse_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| divan::black_box(divan::black_box(layout).reverse_axes()));
}

#[divan::bench]
fn fixed_4d_swap_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).swap_axes(divan::black_box(1), divan::black_box(3)),
        )
    });
}

#[divan::bench]
fn fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let order = PERM_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout).permute_axes(&divan::black_box(order)))
    });
}

#[divan::bench]
fn fixed_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout).invert_axis(divan::black_box(2)))
    });
}

#[divan::bench]
fn fixed_4d_slice_axis_range(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let range = 4_usize..28;
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout)
                .slice_axis(divan::black_box(2), divan::black_box(range.clone())),
        )
    });
}

#[divan::bench]
fn fixed_4d_slice_axis_signed(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let range = -28_isize..-4;
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout)
                .slice_axis(divan::black_box(2), divan::black_box(range.clone())),
        )
    });
}

#[divan::bench]
fn fixed_4d_step_axis_positive(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).step_axis(divan::black_box(2), divan::black_box(2)),
        )
    });
}

#[divan::bench]
fn fixed_4d_step_axis_negative(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).step_axis(divan::black_box(2), divan::black_box(-2)),
        )
    });
}

#[divan::bench]
fn fixed_4d_split_at(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).split_at(divan::black_box(2), divan::black_box(16)),
        )
    });
}

#[divan::bench]
fn fixed_4d_offsets_fold(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([512, 64, 8, 1]))
    else {
        unreachable!()
    };
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(&layout)
                .offsets()
                .fold(0_isize, isize::wrapping_add),
        )
    });
}

#[divan::bench]
fn fixed_4d_offsets_fold_strided(bencher: Bencher<'_, '_>) {
    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([8, 8, 8, 8]), StridesN::new([1, 8, 64, 512]))
    else {
        unreachable!()
    };
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(&layout)
                .offsets()
                .fold(0_isize, isize::wrapping_add),
        )
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_offset(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let index = INDEX_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(&layout).offset(&divan::black_box(index)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_is_unique(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher.bench_local(|| divan::black_box(divan::black_box(&layout).is_unique()));
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let order = PERM_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout.clone()).permute_axes(&divan::black_box(order)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_invert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout.clone()).invert_axis(divan::black_box(2)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_slice_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let range = -28_isize..-4;
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout.clone())
                .slice_axis(divan::black_box(2), divan::black_box(range.clone())),
        )
    });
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
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(&layout)
                .offsets()
                .fold(0_isize, isize::wrapping_add),
        )
    });
}

#[divan::bench]
fn fixed_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).index_axis(divan::black_box(2), divan::black_box(13)),
        )
    });
}

#[divan::bench]
fn fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout).insert_axis(divan::black_box(2)))
    });
}

#[divan::bench]
fn fixed_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout).merge_axes(divan::black_box(1), divan::black_box(2)),
        )
    });
}

#[divan::bench]
fn fixed_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([1, 64]), StridesN::new([64, 1])) else {
        unreachable!()
    };
    let target = ShapeN::new([8, 16, 32, 64]);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout).broadcast(divan::black_box(target)))
    });
}

#[divan::bench]
fn fixed_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = fixed_layout_4d();
    let target = ShapeN::new([128, 2048]);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout).reshape(divan::black_box(target)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_index_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout.clone()).index_axis(divan::black_box(2), divan::black_box(13)),
        )
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout.clone()).insert_axis(divan::black_box(2)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_merge_axes(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout.clone()).merge_axes(divan::black_box(1), divan::black_box(2)),
        )
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_2d_to_4d_broadcast(bencher: Bencher<'_, '_>) {
    let Some(layout) = StridedLayout::try_new(ShapeDyn::new(&[1, 64]), StridesDyn::new(&[64, 1]))
    else {
        unreachable!()
    };
    let target = ShapeDyn::new(&[8, 16, 32, 64]);
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(layout.clone()).broadcast(divan::black_box(target.clone())),
        )
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn dyn_4d_to_2d_reshape(bencher: Bencher<'_, '_>) {
    let layout = dyn_layout_4d();
    let target = ShapeDyn::new(&[128, 2048]);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(layout.clone()).reshape(divan::black_box(target.clone())))
    });
}

#[divan::bench]
fn shape_fixed_4d_resize_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(shape).resize_axis(divan::black_box(2), divan::black_box(48)),
        )
    });
}

#[divan::bench]
fn shape_fixed_4d_permute_axes(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    let order = PERM_4D;
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(shape).permute_axes(&divan::black_box(order)))
    });
}

#[divan::bench]
fn shape_fixed_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher
        .bench_local(|| divan::black_box(divan::black_box(shape).remove_axis(divan::black_box(2))));
}

#[divan::bench]
fn shape_fixed_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeN::new(SHAPE_4D);
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(shape).insert_axis(divan::black_box(2), divan::black_box(12)),
        )
    });
}

#[divan::bench]
fn shape_fixed_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeN::new([8, 1, 32, 1]);
    let rhs = ShapeN::new([1, 16, 1, 64]);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(lhs).broadcast_with(&divan::black_box(rhs)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_remove_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(shape.clone()).remove_axis(divan::black_box(2)))
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_4d_insert_axis(bencher: Bencher<'_, '_>) {
    let shape = ShapeDyn::new(&SHAPE_4D);
    bencher.bench_local(|| {
        divan::black_box(
            divan::black_box(shape.clone()).insert_axis(divan::black_box(2), divan::black_box(12)),
        )
    });
}

#[cfg(feature = "alloc")]
#[divan::bench]
fn shape_dyn_2d_4d_broadcast_with(bencher: Bencher<'_, '_>) {
    let lhs = ShapeDyn::new(&[1, 64]);
    let rhs = ShapeDyn::new(&[8, 16, 32, 1]);
    bencher.bench_local(|| {
        divan::black_box(divan::black_box(&lhs).broadcast_with(divan::black_box(&rhs)))
    });
}
