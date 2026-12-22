use hegel::{TestCase, generators as gs};
use nd_layout::{
    DensePlacement, Extent, IndexSpace, LaneLayout, Layout, Offsets, Order, Ranked, Traverse,
};

#[test]
fn lane_layout_handles_empty_unit_negative_and_overflow() {
    let Some(empty) = LaneLayout::try_new(0, isize::MAX) else {
        unreachable!();
    };
    assert_eq!(empty.ndim(), 1);
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert_eq!(empty.extent(), None);
    assert!(empty.is_unique());
    assert_eq!(
        empty
            .ordered_plan(Order::RowMajor)
            .and_then(|plan| plan.contiguous_len()),
        Some(0)
    );
    assert_eq!(
        Offsets::new(&empty, Order::RowMajor).collect::<Vec<_>>(),
        Vec::<isize>::new()
    );

    let Some(unit) = LaneLayout::try_new(1, 0) else {
        unreachable!();
    };
    assert_eq!(unit.offset(&[0]), Some(0));
    assert_eq!(unit.offset(&[1]), None);
    assert_eq!(unit.extent(), Some(Extent { min: 0, max: 0 }));
    assert!(unit.is_unique());
    assert_eq!(
        unit.ordered_plan(Order::RowMajor)
            .and_then(|plan| plan.contiguous_len()),
        Some(1)
    );

    let Some(neg) = LaneLayout::try_new(4, -3) else {
        unreachable!();
    };
    assert_eq!(neg.extent(), Some(Extent { min: -9, max: 0 }));
    assert!(neg.is_unique());
    assert_eq!(
        neg.ordered_plan(Order::RowMajor)
            .and_then(|plan| plan.contiguous_len()),
        None
    );
    assert_eq!(
        Offsets::new(&neg, Order::RowMajor).collect::<Vec<_>>(),
        vec![0, -3, -6, -9]
    );
    assert_eq!(
        Offsets::new(&neg, Order::RowMajor)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>(),
        vec![-9, -6, -3, 0]
    );

    let Some(zero_stride) = LaneLayout::try_new(3, 0) else {
        unreachable!();
    };
    assert!(!zero_stride.is_unique());
    assert_eq!(
        Offsets::new(&zero_stride, Order::RowMajor).collect::<Vec<_>>(),
        vec![0, 0, 0]
    );

    assert_eq!(LaneLayout::try_new(3, isize::MAX), None);
    assert_eq!(
        LaneLayout::try_new(2, isize::MIN),
        Some(LaneLayout::try_new(2, isize::MIN).unwrap())
    );

    let Some(plan) = neg.lane_plan(0) else {
        unreachable!();
    };
    assert_eq!(plan.outer().len(), Some(1));
    assert_eq!(*plan.inner(), neg);
    assert_eq!(plan.outer().offsets().collect::<Vec<_>>(), vec![0]);
    assert_eq!(neg.lane_plan(1), None);
}

#[hegel::test]
fn lane_layout_offsets_and_plans_match_formula(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(16));
    let stride = tc.draw(gs::integers::<isize>().min_value(-16).max_value(16));

    let Some(lane) = LaneLayout::try_new(len, stride) else {
        unreachable!();
    };

    let expected: Vec<isize> = (0..len)
        .map(|i| isize::try_from(i).unwrap_or(0) * stride)
        .collect();
    assert_eq!(
        Offsets::new(&lane, Order::RowMajor).collect::<Vec<_>>(),
        expected
    );

    for (i, &exp) in expected.iter().enumerate() {
        assert!(lane.contains(&[i]));
        assert_eq!(lane.offset(&[i]), Some(exp));
        assert_eq!(lane.offset_unchecked(&[i]), exp);
    }
    assert!(!lane.contains(&[len]));
    assert_eq!(lane.offset(&[len]), None);

    let Some(ordered) = lane.ordered_plan(Order::RowMajor) else {
        unreachable!();
    };
    assert_eq!(ordered.len(), Some(len));
    assert_eq!(ordered.into_offsets().collect::<Vec<_>>(), expected);
}

#[test]
fn dense_placement_validation_handles_lane_edge_cases() {
    let dense = LaneLayout::try_new(3, 1).unwrap();
    assert!(DensePlacement::try_new(dense).is_some());

    let overlapping = LaneLayout::try_new(3, 0).unwrap();
    assert_eq!(DensePlacement::try_new(overlapping), None);

    let sparse = LaneLayout::try_new(3, 2).unwrap();
    assert_eq!(DensePlacement::try_new(sparse), None);

    let negative = LaneLayout::try_new(3, -1).unwrap();
    assert_eq!(DensePlacement::try_new(negative), None);

    let unit_zero_stride = LaneLayout::try_new(1, 0).unwrap();
    assert!(DensePlacement::try_new(unit_zero_stride).is_some());

    let empty = LaneLayout::try_new(0, isize::MAX).unwrap();
    assert!(DensePlacement::try_new(empty).is_some());
}

#[hegel::test]
fn dense_placement_validation_matches_lane_image(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().min_value(0).max_value(8));
    let stride = tc.draw(gs::integers::<isize>().min_value(-8).max_value(8));
    let Some(lane) = LaneLayout::try_new(len, stride) else {
        unreachable!();
    };

    let mut offsets = Offsets::new(&lane, Order::RowMajor).collect::<Vec<_>>();
    offsets.sort_unstable();
    let dense = (0..len)
        .map(|index| isize::try_from(index).unwrap())
        .collect::<Vec<_>>();

    assert_eq!(DensePlacement::try_new(lane).is_some(), offsets == dense);
}
