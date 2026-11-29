use nd_array::{SliceDenseLanes, SliceFixedLanes, SliceStridedLanes, SliceView, SliceViewExt};
use nd_core::{RefLane, RefLanes};
use nd_layout::{IndexSpace, ShapeN, SplitAxis};
use nd_slice_storage::SliceStorage;
use nd_strided_layout::StridedLayout;
use nd_strided_layout::{AffineLanes, ContiguousLanes, PositionalLanes};

struct ObservedLanePlan;

struct ObservedLaneIter<'a, 'data>
where
    'data: 'a,
{
    inner: <PositionalLanes as RefLanes<SliceStorage<'data, i32>, StridedLayout<2>>>::Lanes<'a>,
}

impl<'data> RefLanes<SliceStorage<'data, i32>, StridedLayout<2>> for ObservedLanePlan {
    type Lane<'a>
        = <PositionalLanes as RefLanes<SliceStorage<'data, i32>, StridedLayout<2>>>::Lane<'a>
    where
        SliceStorage<'data, i32>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    type Lanes<'a>
        = ObservedLaneIter<'a, 'data>
    where
        SliceStorage<'data, i32>: 'a,
        StridedLayout<2>: 'a,
        Self: 'a;

    fn lanes<'a>(
        self,
        storage: &'a SliceStorage<'data, i32>,
        layout: &'a StridedLayout<2>,
        zero_position: &'a usize,
    ) -> Option<Self::Lanes<'a>>
    where
        Self: 'a,
    {
        let inner = PositionalLanes::along(0).lanes(storage, layout, zero_position)?;
        Some(ObservedLaneIter { inner })
    }
}

impl<'a, 'data> Iterator for ObservedLaneIter<'a, 'data>
where
    'data: 'a,
{
    type Item = <PositionalLanes as RefLanes<SliceStorage<'data, i32>, StridedLayout<2>>>::Lane<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

fn lane_values<'a, 'data, P>(
    view: &'a SliceView<'data, i32, StridedLayout<2>>,
    plan: P,
) -> Option<Vec<Vec<i32>>>
where
    'data: 'a,
    P: RefLanes<SliceStorage<'data, i32>, StridedLayout<2>> + 'a,
    P::Lane<'a>: RefLane<Elem = i32>,
{
    let lanes = view.lanes_with(plan)?;
    Some(
        lanes
            .map(|lane| lane.iter().map(|value| *value).collect::<Vec<_>>())
            .collect(),
    )
}

fn affine_values(view: &SliceView<'_, i32, StridedLayout<2>>, axis: usize) -> Vec<Vec<i32>> {
    let Some(values) = lane_values(view, AffineLanes::along(axis)) else {
        unreachable!()
    };
    values
}

fn positional_values(view: &SliceView<'_, i32, StridedLayout<2>>, axis: usize) -> Vec<Vec<i32>> {
    let Some(values) = lane_values(view, PositionalLanes::along(axis)) else {
        unreachable!()
    };
    values
}

fn contiguous_values(view: &SliceView<'_, i32, StridedLayout<2>>, axis: usize) -> Vec<Vec<i32>> {
    let Some(values) = lane_values(view, ContiguousLanes::along(axis)) else {
        unreachable!()
    };
    values
}

fn dense_values(view: &SliceView<'_, i32, StridedLayout<2>>, axis: usize) -> Vec<Vec<i32>> {
    let Some(values) = lane_values(view, SliceDenseLanes::along(axis)) else {
        unreachable!()
    };
    values
}

fn fixed_values(view: &SliceView<'_, i32, StridedLayout<2>>, axis: usize) -> Vec<Vec<i32>> {
    let Some(values) = lane_values(view, SliceFixedLanes::<3>::along(axis)) else {
        unreachable!()
    };
    values
}

#[test]
fn axis_split_preserves_rank_with_unit_axes() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some((origins, body)) = layout.split_axis(0) else {
        unreachable!()
    };

    assert_eq!(origins.shape().as_array(), &[1, 2]);
    assert_eq!(origins.strides(), &[1, 3]);
    assert_eq!(body.shape().as_array(), &[3, 1]);
    assert_eq!(body.strides(), &[1, 3]);
}

fn assert_three_element_lane<Lane>(lane: &Lane)
where
    Lane: RefLane<Elem = i32>,
{
    assert_eq!(lane.len(), 3);
    assert!(!lane.is_empty());
    assert_eq!(lane.get(0).map(|value| *value), Some(1));
    assert_eq!(lane.get(1).map(|value| *value), Some(2));
    assert_eq!(lane.get(2).map(|value| *value), Some(3));
    assert_eq!(lane.get(3).map(|value| *value), None);
    assert_eq!(
        lane.iter().map(|value| *value).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
    assert_eq!(
        lane.iter().map(|value| *value).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

#[test]
fn lanes_are_persistent_random_access_sequences() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    let Some(mut lanes) = view.lanes_with(PositionalLanes::along(0)) else {
        unreachable!()
    };
    let Some(lane) = lanes.next() else {
        unreachable!()
    };
    assert_three_element_lane(&lane);

    let Some(mut lanes) = view.lanes_with(AffineLanes::along(0)) else {
        unreachable!()
    };
    let Some(lane) = lanes.next() else {
        unreachable!()
    };
    assert_three_element_lane(&lane);

    let Some(mut lanes) = view.lanes_with(ContiguousLanes::along(0)) else {
        unreachable!()
    };
    let Some(lane) = lanes.next() else {
        unreachable!()
    };
    assert_three_element_lane(&lane);

    let Some(mut lanes) = view.lanes_with(SliceDenseLanes::along(0)) else {
        unreachable!()
    };
    let Some(lane) = lanes.next() else {
        unreachable!()
    };
    assert_three_element_lane(&lane);

    let Some(mut lanes) = view.lanes_with(SliceFixedLanes::<3>::along(0)) else {
        unreachable!()
    };
    let Some(lane) = lanes.next() else {
        unreachable!()
    };
    assert_three_element_lane(&lane);
}

#[test]
fn fixed_lane_references_can_use_the_backing_lifetime() {
    let data = [1, 2, 3, 4, 5, 6];
    let value = {
        let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
            unreachable!()
        };
        let Some(view) = SliceView::try_new(&data, layout, 0) else {
            unreachable!()
        };
        let Some(mut lanes) = view.lanes_with(SliceFixedLanes::<3>::along(0)) else {
            unreachable!()
        };
        let Some(lane) = lanes.next() else {
            unreachable!()
        };
        let Some(value) = lane.get(1) else {
            unreachable!()
        };
        value
    };

    assert_eq!(*value, 2);
}

#[test]
fn positional_lanes_follow_vector_major_geometry() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        positional_values(&view, 0),
        vec![vec![1, 2, 3], vec![4, 5, 6]]
    );
}

#[test]
fn positional_lanes_follow_row_major_geometry() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        positional_values(&view, 1),
        vec![vec![1, 2, 3], vec![4, 5, 6]]
    );
}

#[test]
fn affine_lanes_follow_vector_major_geometry() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(affine_values(&view, 0), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn affine_lanes_follow_strided_lane_interiors() {
    let data = [1, 99, 2, 99, 3, 99];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 1]), [2, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(affine_values(&view, 0), vec![vec![1, 2, 3]]);
}

#[test]
fn contiguous_lanes_cover_dense_vector_major_lanes() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        contiguous_values(&view, 0),
        vec![vec![1, 2, 3], vec![4, 5, 6]]
    );
}

#[test]
fn contiguous_lanes_cover_gapped_row_lanes() {
    let data = [1, 2, 3, 99, 4, 5, 6, 99];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        contiguous_values(&view, 1),
        vec![vec![1, 2, 3], vec![4, 5, 6]]
    );
}

#[test]
fn contiguous_lanes_reject_strided_lane_interiors() {
    let data = [1, 99, 2, 99, 3, 99];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 1]), [2, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert!(view.lanes_with(ContiguousLanes::along(0)).is_none());
    assert_eq!(positional_values(&view, 0), vec![vec![1, 2, 3]]);
}

#[test]
fn dense_lanes_use_vector_major_chunks() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(dense_values(&view, 0), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn dense_lanes_use_row_major_chunks() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(dense_values(&view, 1), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn dense_lanes_reject_gapped_lane_sequences() {
    let data = [1, 2, 3, 99, 4, 5, 6, 99];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert!(view.lanes_with(SliceDenseLanes::along(1)).is_none());
}

#[test]
fn fixed_lanes_use_dense_vector_major_chunks() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(fixed_values(&view, 0), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn fixed_lanes_use_dense_row_major_chunks() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(fixed_values(&view, 1), vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn fixed_lanes_reject_gapped_lane_sequences() {
    let data = [1, 2, 3, 99, 4, 5, 6, 99];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert!(view.lanes_with(SliceFixedLanes::<3>::along(1)).is_none());
}

#[test]
fn empty_lane_bodies_still_have_logical_lane_counts() {
    let data: [i32; 0] = [];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([0, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert_eq!(positional_values(&view, 0), vec![Vec::new(), Vec::new()]);
    assert_eq!(affine_values(&view, 0), vec![Vec::new(), Vec::new()]);
    assert_eq!(contiguous_values(&view, 0), vec![Vec::new(), Vec::new()]);
}

#[test]
fn downstream_lane_plans_can_wrap_existing_plans() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };
    let Some(lanes) = view.lanes_with(ObservedLanePlan) else {
        unreachable!()
    };

    let values = lanes
        .map(|lane| lane.iter().copied().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    assert_eq!(values, vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn invalid_lane_axes_are_rejected() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, 2]), [1, 3]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    assert!(view.lanes_with(PositionalLanes::along(2)).is_none());
    assert!(view.lanes_with(AffineLanes::along(2)).is_none());
    assert!(view.lanes_with(ContiguousLanes::along(2)).is_none());
    assert!(view.lanes_with(SliceDenseLanes::along(2)).is_none());
    assert!(view.lanes_with(SliceFixedLanes::<3>::along(2)).is_none());
}

#[test]
fn adaptive_lanes_use_contiguous_rank_two_rows() {
    let data = [1, 2, 3, 4, 5, 6];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [3, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    let Some(values) = lane_values(&view, SliceStridedLanes::along(1)) else {
        unreachable!()
    };
    assert_eq!(values, vec![vec![1, 2, 3], vec![4, 5, 6]]);
}

#[test]
fn adaptive_lanes_cover_rank_three_origins() {
    let data: Vec<_> = (0..24).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), [12, 4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };
    let Some(lanes) = view.lanes_with(SliceStridedLanes::along(2)) else {
        unreachable!()
    };

    let values = lanes
        .map(|lane| lane.iter().copied().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for i in 0..2 {
        for j in 0..3 {
            expected.push((0..4).map(|k| data[i * 12 + j * 4 + k]).collect::<Vec<_>>());
        }
    }
    assert_eq!(values, expected);
}

#[test]
fn adaptive_lanes_cover_strided_interiors() {
    let data: Vec<_> = (0..30).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), [15, 1, 4]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };
    let Some(lanes) = view.lanes_with(SliceStridedLanes::along(1)) else {
        unreachable!()
    };

    let values = lanes
        .map(|lane| lane.iter().copied().collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let mut expected = Vec::new();
    for i in 0..2 {
        for k in 0..4 {
            expected.push((0..3).map(|j| data[i * 15 + j + k * 4]).collect::<Vec<_>>());
        }
    }
    assert_eq!(values, expected);
}
