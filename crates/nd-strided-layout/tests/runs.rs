use nd_layout::ShapeN;
use nd_strided_layout::StridedLayout;

#[test]
fn contiguous_rank_three_layout_coalesces_into_one_run() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), [12, 4, 1]) else {
        unreachable!()
    };
    let Some(mut runs) = layout.unit_stride_runs() else {
        unreachable!()
    };

    let Some(run) = runs.next() else {
        unreachable!()
    };
    assert_eq!(run.offset(), 0);
    assert_eq!(run.len(), 24);
    assert_eq!(runs.next(), None);
}

#[test]
fn permuted_dense_layout_coalesces_in_memory_order() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), [4, 8, 1]) else {
        unreachable!()
    };
    let Some(mut runs) = layout.unit_stride_runs() else {
        unreachable!()
    };

    let Some(run) = runs.next() else {
        unreachable!()
    };
    assert_eq!(run.offset(), 0);
    assert_eq!(run.len(), 24);
    assert_eq!(runs.next(), None);
}

#[test]
fn gapped_layout_produces_one_run_per_outer_position() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(runs) = layout.unit_stride_runs() else {
        unreachable!()
    };

    let collected = runs
        .map(|run| (run.offset(), run.len()))
        .collect::<Vec<_>>();
    assert_eq!(collected, vec![(0, 3), (4, 3)]);
}

#[test]
fn negative_strides_are_not_unit_stride_runs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, -1]) else {
        unreachable!()
    };

    assert!(layout.unit_stride_runs().is_none());
}

#[test]
fn zero_stride_axes_are_not_unit_stride_runs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, 0]) else {
        unreachable!()
    };

    assert!(layout.unit_stride_runs().is_none());
}

#[test]
fn empty_layout_produces_empty_runs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([0, 3]), [3, 1]) else {
        unreachable!()
    };
    let Some(mut runs) = layout.unit_stride_runs() else {
        unreachable!()
    };

    assert_eq!(runs.next(), None);
    assert_eq!(runs.len(), 0);
}

#[test]
fn single_element_layout_produces_one_singleton_run() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([1, 1]), [9, -4]) else {
        unreachable!()
    };
    let Some(mut runs) = layout.unit_stride_runs() else {
        unreachable!()
    };

    let Some(run) = runs.next() else {
        unreachable!()
    };
    assert_eq!(run.offset(), 0);
    assert_eq!(run.len(), 1);
    assert_eq!(runs.next(), None);
}
