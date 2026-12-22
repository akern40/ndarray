extern crate alloc;

use alloc::collections::BTreeSet;

use hegel::{TestCase, generators as gs};
use nd_layout::{
    AffineAxis, AffinePlan, AxisChunkPlan, AxisStrides, ConstRank, Extent, IndexSpace, LaneLayout,
    Layout, Offsets, Order, Ranked, ShapeN, TilePlan, Traverse, has_disjoint_strides,
};

#[hegel::composite]
fn axes(tc: &TestCase) -> Vec<AffineAxis> {
    let rank = tc.draw(gs::integers::<usize>().max_value(3));
    (0..rank)
        .map(|_| {
            let len = tc.draw(gs::integers::<usize>().max_value(4));
            let stride = tc.draw(gs::integers::<isize>().min_value(-6).max_value(6));
            AffineAxis::new(len, stride)
        })
        .collect()
}

#[hegel::composite]
fn lanes(tc: &TestCase) -> LaneLayout {
    let len = tc.draw(gs::integers::<usize>().max_value(4));
    let stride = tc.draw(gs::integers::<isize>().min_value(-4).max_value(4));
    let Some(lane) = LaneLayout::try_new(len, stride) else {
        unreachable!()
    };
    lane
}

fn hull(offsets: impl IntoIterator<Item = isize>) -> Option<Extent> {
    offsets.into_iter().fold(None, |extent, offset| {
        let point = Extent {
            min: offset,
            max: offset,
        };
        Some(extent.map_or(point, |extent: Extent| extent.hull(point)))
    })
}

#[hegel::test]
fn plan_extent_and_uniqueness_agree_with_visited_offsets(tc: TestCase) {
    let axes = tc.draw(axes());
    let plans = [
        AffinePlan::<ConstRank<3>>::normalize_unordered(axes.iter().copied()).unwrap(),
        AffinePlan::<ConstRank<3>>::normalize_ordered(Order::RowMajor, axes.iter().copied())
            .unwrap(),
        AffinePlan::<ConstRank<3>>::normalize_ordered(Order::ColMajor, axes.iter().copied())
            .unwrap(),
    ];
    for plan in plans {
        let offsets: Vec<_> = plan.offsets().collect();
        let distinct: BTreeSet<_> = offsets.iter().copied().collect();
        assert_eq!(plan.extent(), hull(offsets.iter().copied()));
        assert_eq!(plan.len(), Some(offsets.len()));
        if plan.is_unique() {
            assert_eq!(distinct.len(), offsets.len());
        }
    }
}

#[test]
fn plans_of_dense_and_repeating_axes_report_uniqueness() {
    let plan = |axes: [AffineAxis; 2]| {
        AffinePlan::<ConstRank<2>>::normalize_ordered(Order::RowMajor, axes).unwrap()
    };
    assert!(plan([AffineAxis::new(3, 4), AffineAxis::new(4, 1)]).is_unique());
    assert!(plan([AffineAxis::new(4, 1), AffineAxis::new(3, -4)]).is_unique());
    assert!(!plan([AffineAxis::new(3, 0), AffineAxis::new(4, 1)]).is_unique());
    assert!(!plan([AffineAxis::new(3, 1), AffineAxis::new(4, 1)]).is_unique());
}

#[hegel::test]
fn tile_extent_is_the_hull_of_every_tile(tc: TestCase) {
    let outer = tc.draw(lanes());
    let inner = tc.draw(lanes());
    let offsets = Offsets::new(&outer, Order::RowMajor)
        .flat_map(|base| Offsets::new(&inner, Order::RowMajor).map(move |offset| base + offset));
    assert_eq!(TilePlan::new(outer, inner).extent(), hull(offsets));
}

#[hegel::test]
fn axis_chunk_extent_is_the_hull_of_every_chunk(tc: TestCase) {
    let count = tc.draw(gs::integers::<usize>().max_value(4));
    let chunk = tc.draw(lanes());
    let stride = tc.draw(gs::integers::<isize>().min_value(-6).max_value(6));
    let last = tc.draw(lanes());
    let last_offset = tc.draw(gs::integers::<isize>().min_value(-6).max_value(6));
    let remainder = tc.draw(gs::booleans()).then_some((last, last_offset));
    let plan = AxisChunkPlan::new(count, chunk, stride, remainder);

    let offsets: Vec<_> = (0..plan.len())
        .filter_map(|index| plan.chunk_at(index))
        .flat_map(|(chunk, base)| {
            Offsets::new(chunk, Order::RowMajor).map(move |offset| base + offset)
        })
        .collect();
    assert_eq!(plan.extent(), hull(offsets));
}

struct Lying {
    lane: LaneLayout,
    plan_axis: AffineAxis,
}

impl Ranked for Lying {
    type NDim = ConstRank<1>;

    fn ndim(&self) -> usize {
        1
    }
}

impl IndexSpace for Lying {
    type Shape = ShapeN<1>;
    type Index = [usize; 1];

    fn shape(&self) -> &Self::Shape {
        self.lane.shape()
    }

    fn contains(&self, index: &Self::Index) -> bool {
        self.lane.contains(index)
    }
}

unsafe impl Layout for Lying {
    fn offset(&self, index: &Self::Index) -> Option<isize> {
        self.lane.offset(index)
    }

    fn offset_unchecked(&self, index: &Self::Index) -> isize {
        self.lane.offset_unchecked(index)
    }

    fn extent(&self) -> Option<Extent> {
        self.lane.extent()
    }

    fn is_unique(&self) -> bool {
        self.lane.is_unique()
    }
}

impl AxisStrides for Lying {}

impl Traverse for Lying {
    fn ordered_plan(&self, order: Order) -> Option<AffinePlan<Self::NDim>> {
        AffinePlan::normalize_ordered(order, [self.plan_axis])
    }
}

#[hegel::test]
fn a_lying_plan_never_escapes_the_layout(tc: TestCase) {
    let lane = tc.draw(lanes());
    let plan_axis = AffineAxis::new(
        tc.draw(gs::integers::<usize>().max_value(8)),
        tc.draw(gs::integers::<isize>()),
    );
    let truth: Vec<_> = Offsets::new(&lane, Order::RowMajor).collect();
    let layout = Lying { lane, plan_axis };

    let visited: Vec<_> = Offsets::new(&layout, Order::RowMajor).collect();
    assert_eq!(visited.len(), truth.len());
    for offset in visited {
        let extent = layout.extent().unwrap();
        assert!(extent.min <= offset && offset <= extent.max);
    }
}

#[test]
fn repeated_strides_are_not_disjoint() {
    let lane = |len, stride| LaneLayout::try_new(len, stride).unwrap();
    assert!(has_disjoint_strides(&lane(4, -2)));
    assert!(has_disjoint_strides(&lane(1, 0)));
    assert!(!has_disjoint_strides(&lane(4, 0)));
}
