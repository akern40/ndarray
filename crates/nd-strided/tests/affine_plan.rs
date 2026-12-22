use hegel::{TestCase, generators as gs};
#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{AffineAxis, AffinePlan, AxisBacking, ConstRank, Offsets, Order, ShapeN, Traverse};
use nd_strided::{StridedLayout, StridedLayoutN, StridesN};
#[cfg(feature = "alloc")]
use nd_strided::{StridedLayoutDyn, StridesDyn};

fn assert_minimally_coalesced<R: AxisBacking>(plan: &AffinePlan<R>) {
    let axes: Vec<_> = plan.axes().collect();
    for pair in axes.windows(2) {
        let [prev, next] = *pair else { unreachable!() };
        if let Ok(len) = isize::try_from(prev.len())
            && let Some(expected) = len.checked_mul(prev.stride())
        {
            assert_ne!(expected, next.stride());
        }
    }
}

#[test]
fn empty_layout_produces_empty_plans() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([0, 4]), StridesN::new([isize::MIN, 1]))
    else {
        unreachable!()
    };

    let Some(unordered) = layout.unordered_plan() else {
        unreachable!()
    };
    let Some(ordered) = layout.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };

    assert!(unordered.is_empty());
    assert!(ordered.is_empty());
    assert_eq!(unordered.inner(), None);
    assert_eq!(ordered.inner(), None);
    assert_eq!(unordered.offsets().count(), 0);
    assert_eq!(ordered.offsets().count(), 0);
}

#[test]
fn rank_zero_and_all_unit_layouts_yield_single_zero_offset() {
    let Some(rank0) = StridedLayout::try_new(ShapeN::new([]), StridesN::new([])) else {
        unreachable!()
    };
    let Some(units) = StridedLayout::try_new(ShapeN::new([1, 1, 1]), StridesN::new([9, -5, 0]))
    else {
        unreachable!()
    };

    for order in [None, Some(Order::RowMajor)] {
        assert_single_zero_offset(&rank0, order);
        assert_single_zero_offset(&units, order);
    }
}

fn assert_single_zero_offset<L: Traverse>(layout: &L, order: Option<Order>) {
    let plan = match order {
        Some(order) => layout.ordered_plan(order),
        None => layout.unordered_plan(),
    };
    let Some(plan) = plan else { unreachable!() };
    assert_eq!(plan.base_offset(), 0);
    assert_eq!(plan.axes().collect::<Vec<_>>(), vec![AffineAxis::new(1, 1)]);
    assert_eq!(plan.offsets().collect::<Vec<_>>(), vec![0]);
}

#[test]
fn contiguous_row_and_col_major_coalesce_to_single_unit_axis() {
    let Some(row) = StridedLayoutN::contiguous(ShapeN::new([3, 4, 5]), Order::RowMajor) else {
        unreachable!()
    };
    let Some(col) = StridedLayoutN::contiguous(ShapeN::new([3, 4, 5]), Order::ColMajor) else {
        unreachable!()
    };

    let Some(row_unordered) = row.unordered_plan() else {
        unreachable!()
    };
    let Some(row_ordered) = row.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };
    let Some(col_unordered) = col.unordered_plan() else {
        unreachable!()
    };

    assert_eq!(
        row_unordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(60, 1)]
    );
    assert_eq!(
        row_ordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(60, 1)]
    );
    assert_eq!(
        col_unordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(60, 1)]
    );
}

#[test]
fn negative_strides_flip_in_unordered_and_stay_negative_in_ordered() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([-3, -1])) else {
        unreachable!()
    };

    let Some(unordered) = layout.unordered_plan() else {
        unreachable!()
    };
    let Some(ordered) = layout.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };

    assert_eq!(unordered.base_offset(), -5);
    assert_eq!(
        unordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(6, 1)]
    );
    assert_eq!(
        unordered.offsets().collect::<Vec<_>>(),
        vec![-5, -4, -3, -2, -1, 0]
    );

    assert_eq!(ordered.base_offset(), 0);
    assert_eq!(
        ordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(6, -1)]
    );
    assert_eq!(
        ordered.offsets().collect::<Vec<_>>(),
        vec![0, -1, -2, -3, -4, -5]
    );
}

#[test]
fn zero_strides_stay_outermost_in_unordered_and_coalesce_together() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), StridesN::new([0, 0, 1]))
    else {
        unreachable!()
    };

    let Some(unordered) = layout.unordered_plan() else {
        unreachable!()
    };
    let Some(ordered) = layout.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };

    assert_eq!(
        unordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(4, 1), AffineAxis::new(6, 0)]
    );
    assert_eq!(
        ordered.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(4, 1), AffineAxis::new(6, 0)]
    );
}

#[test]
fn try_from_axes_supports_custom_affine_plans() {
    let Some(plan) = AffinePlan::<ConstRank<2>>::try_from_axes(
        10,
        &[AffineAxis::new(2, 1), AffineAxis::new(3, 4)],
    ) else {
        unreachable!()
    };
    assert_eq!(
        plan.offsets().collect::<Vec<_>>(),
        vec![10, 11, 14, 15, 18, 19]
    );
}

#[cfg(feature = "alloc")]
#[test]
fn high_rank_dynamic_layout_uses_heap_fallback_correctly() {
    let dims = vec![2; 14];
    let mut strides = vec![0isize; 14];
    let mut stride = 1isize;
    for s in strides.iter_mut().rev() {
        *s = stride;
        stride *= 3;
    }
    let shape = ShapeDyn::new(&dims);
    let Some(layout) = StridedLayoutDyn::try_new(shape, StridesDyn::new(&strides)) else {
        unreachable!()
    };

    let Some(ordered) = layout.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };
    let Some(unordered) = layout.unordered_plan() else {
        unreachable!()
    };

    assert_eq!(ordered.ndim(), 14);
    assert_eq!(unordered.ndim(), 14);

    let expected: Vec<_> = Offsets::new(&layout, Order::RowMajor).collect();
    assert_eq!(ordered.offsets().collect::<Vec<_>>(), expected);
    assert_eq!(unordered.offsets().collect::<Vec<_>>(), expected);
}

fn check_layout_plans<L: Traverse>(layout: &L) {
    let expected: Vec<_> = Offsets::new(&layout, Order::RowMajor).collect();

    let Some(ordered) = layout.ordered_plan(Order::RowMajor) else {
        unreachable!()
    };
    assert_minimally_coalesced(&ordered);
    let ordered_offsets: Vec<_> = ordered.offsets().collect();
    assert_eq!(ordered_offsets, expected);

    let Some(unordered) = layout.unordered_plan() else {
        unreachable!()
    };
    assert_minimally_coalesced(&unordered);
    for axis in unordered.axes() {
        assert!(axis.stride() >= 0);
    }
    if unordered.axes().any(|a| a.stride() > 0)
        && let Some(inner) = unordered.inner()
    {
        assert!(inner.stride() > 0);
    }

    let mut expected_sorted = expected;
    expected_sorted.sort_unstable();
    let mut unordered_sorted: Vec<_> = unordered.offsets().collect();
    unordered_sorted.sort_unstable();
    assert_eq!(unordered_sorted, expected_sorted);
}

#[hegel::test]
fn affine_plan_matches_layout_offsets_3d(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let d2: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let s0: isize = tc.draw(gs::integers().min_value(-30).max_value(30));
    let s1: isize = tc.draw(gs::integers().min_value(-30).max_value(30));
    let s2: isize = tc.draw(gs::integers().min_value(-30).max_value(30));

    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([d0, d1, d2]), StridesN::new([s0, s1, s2]))
    else {
        unreachable!()
    };
    check_layout_plans(&layout);
}

#[cfg(feature = "alloc")]
#[hegel::test]
fn affine_plan_matches_layout_offsets_dyn(tc: TestCase) {
    let ndim: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let dims: Vec<usize> = tc.draw(
        gs::vecs(gs::integers().min_value(0).max_value(4))
            .min_size(ndim)
            .max_size(ndim),
    );
    let strides: Vec<isize> = tc.draw(
        gs::vecs(gs::integers().min_value(-20).max_value(20))
            .min_size(ndim)
            .max_size(ndim),
    );

    let shape = ShapeDyn::new(&dims);
    let Some(layout) = StridedLayoutDyn::try_new(shape, StridesDyn::new(&strides)) else {
        unreachable!()
    };
    check_layout_plans(&layout);
}

#[hegel::test]
fn lane_plan_covers_exact_layout_offsets_3d(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d2: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let s0: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let s1: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let s2: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(2));

    let Some(layout) =
        StridedLayout::try_new(ShapeN::new([d0, d1, d2]), StridesN::new([s0, s1, s2]))
    else {
        unreachable!()
    };
    let Some(plan) = layout.lane_plan(axis) else {
        unreachable!()
    };

    let (outer, lane) = plan.into_parts();
    let expected_lane_len = [d0, d1, d2][axis];
    assert_eq!(lane.len(), expected_lane_len);

    let mut visited = Vec::new();
    for base in outer.into_offsets() {
        for rel in Offsets::new(&lane, Order::RowMajor) {
            visited.push(base + rel);
        }
    }
    visited.sort_unstable();

    let mut expected: Vec<_> = Offsets::new(&layout, Order::RowMajor).collect();
    expected.sort_unstable();
    assert_eq!(visited, expected);
    assert_eq!(layout.lane_plan(3), None);
}
