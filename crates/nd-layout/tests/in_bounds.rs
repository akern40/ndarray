use hegel::{TestCase, generators as gs};
use nd_layout::{
    AffineAxis, AffinePlan, ConstRank, Extent, InBounds, IndexSpace, LaneLayout, Layout, Order,
    TilePlan, Translate, Traverse,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Slot {
    position: usize,
    len: usize,
}

impl Translate for Slot {
    unsafe fn translated(self, offset: isize) -> Self {
        let Some(position) = self.position.checked_add_signed(offset) else {
            unreachable!()
        };
        assert!(position < self.len);
        Self { position, ..self }
    }
}

#[hegel::composite]
fn lanes(tc: &TestCase) -> LaneLayout {
    let len = tc.draw(gs::integers::<usize>().max_value(5));
    let stride = tc.draw(gs::integers::<isize>().min_value(-4).max_value(4));
    let Some(lane) = LaneLayout::try_new(len, stride) else {
        unreachable!()
    };
    lane
}

fn rooted(lane: LaneLayout) -> InBounds<Slot, LaneLayout> {
    let extent = lane.extent().unwrap_or(Extent::ORIGIN);
    let slot = Slot {
        position: extent.min.unsigned_abs(),
        len: extent.min.unsigned_abs() + extent.max.unsigned_abs() + 1,
    };
    unsafe { InBounds::new_unchecked(slot, lane) }
}

fn assert_reachable(view: &InBounds<Slot, LaneLayout>) {
    for index in 0..view.inner().shape().as_array()[0] {
        assert!(view.position(&[index]).is_some());
    }
}

#[hegel::test]
fn arbitrary_children_are_accepted_exactly_when_contained(tc: TestCase) {
    let parent = tc.draw(lanes());
    let child = tc.draw(lanes());
    let translation = tc.draw(gs::integers::<isize>().min_value(-20).max_value(20));
    let root = rooted(parent);

    let mapped = root.try_map(|_| Some((child, translation)));
    let fits = match (parent.extent(), child.extent()) {
        (_, None) => true,
        (None, Some(_)) => false,
        (Some(parent), Some(child)) => parent.contains(&child.shifted(translation).unwrap()),
    };
    assert_eq!(mapped.is_some(), fits);
    if let Some(mapped) = mapped {
        assert_reachable(&mapped);
        if child.extent().is_none() {
            assert_eq!(mapped.origin(), root.origin());
        }
    }
}

#[hegel::test]
fn overflowing_translations_are_rejected(tc: TestCase) {
    let parent = tc.draw(lanes());
    let translation = tc.draw(gs::integers::<isize>());
    let child = LaneLayout::try_new(2, 1).unwrap();
    if let Some(mapped) = rooted(parent).try_map(|_| Some((child, translation))) {
        assert_reachable(&mapped);
    }
}

#[hegel::test]
fn lowering_to_a_plan_keeps_the_origin(tc: TestCase) {
    let root = rooted(tc.draw(lanes()));
    let ordered = root
        .try_map(|lane| Some((lane.ordered_plan(Order::RowMajor)?, 0)))
        .unwrap();
    let unordered = root
        .try_map(|lane| Some((lane.unordered_plan()?, 0)))
        .unwrap();
    assert_eq!(ordered.origin(), root.origin());
    assert_eq!(unordered.origin(), root.origin());
}

#[test]
fn a_lying_plan_is_rejected() {
    let root = rooted(LaneLayout::try_new(4, 1).unwrap());
    let plan = |axis| AffinePlan::<ConstRank<1>>::normalize_unordered([axis]);
    assert!(
        root.try_map(|_| Some((plan(AffineAxis::new(5, 1))?, 0)))
            .is_none()
    );
    assert!(
        root.try_map(|_| Some((plan(AffineAxis::new(4, 1))?, 1)))
            .is_none()
    );
}

#[test]
fn a_tile_plan_is_checked_as_a_whole() {
    let root = rooted(LaneLayout::try_new(6, 1).unwrap());
    let tiles = |count, len| {
        Some((
            TilePlan::new(LaneLayout::try_new(count, 2)?, LaneLayout::try_new(len, 1)?),
            0,
        ))
    };
    assert!(root.try_map(|_| tiles(3, 2)).is_some());
    assert!(root.try_map(|_| tiles(3, 3)).is_none());
}

#[test]
fn an_origin_outside_the_parent_is_rejected() {
    let root = rooted(LaneLayout::try_new(4, 1).unwrap());
    let shifted = root.try_map(|_| {
        let axes = [AffineAxis::new(2, 1)];
        Some((AffinePlan::<ConstRank<1>>::try_from_axes(4, &axes)?, -3))
    });
    assert!(shifted.is_none());
}
