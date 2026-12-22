use nd_layout::{AffineAxis, AffinePlan, ConstRank, Order};

#[test]
fn empty_and_custom_affine_plans_iterate_expected_offsets() {
    assert!(AffinePlan::<ConstRank<2>>::empty().is_empty());
    assert_eq!(AffinePlan::<ConstRank<2>>::empty().offsets().count(), 0);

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

#[test]
fn normalize_unordered_flips_sorts_and_coalesces() {
    let Some(plan) = AffinePlan::<ConstRank<2>>::normalize_unordered([
        AffineAxis::new(2, -3),
        AffineAxis::new(3, -1),
    ]) else {
        unreachable!()
    };
    assert_eq!(plan.base_offset(), -5);
    assert_eq!(plan.axes().collect::<Vec<_>>(), vec![AffineAxis::new(6, 1)]);
}

#[test]
fn normalize_ordered_preserves_order_and_coalesces() {
    let Some(plan) = AffinePlan::<ConstRank<2>>::normalize_ordered(
        Order::RowMajor,
        [AffineAxis::new(2, -3), AffineAxis::new(3, -1)],
    ) else {
        unreachable!()
    };
    assert_eq!(plan.base_offset(), 0);
    assert_eq!(
        plan.axes().collect::<Vec<_>>(),
        vec![AffineAxis::new(6, -1)]
    );
}
