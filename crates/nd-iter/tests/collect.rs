use core::mem::MaybeUninit;
use core::ops::ControlFlow;

use nd_iter::{CollectError, NdIter, TrustedNdIter};
use nd_layout::{DensePlacement, LaneLayout, ShapeN};

#[derive(Clone, Debug)]
struct LaneIter {
    shape: ShapeN<1>,
    items: Vec<u32>,
}

impl LaneIter {
    fn new(items: Vec<u32>) -> Self {
        Self {
            shape: ShapeN::new([items.len()]),
            items,
        }
    }
}

unsafe impl TrustedNdIter for LaneIter {}

impl NdIter for LaneIter {
    type Item = u32;
    type Shape = ShapeN<1>;

    fn shape(&self) -> &Self::Shape {
        &self.shape
    }

    fn try_fold_indexed<B, F>(self, init: B, mut f: F) -> ControlFlow<B, B>
    where
        F: FnMut(B, &[usize; 1], Self::Item) -> ControlFlow<B, B>,
    {
        let mut acc = init;
        for (index, item) in self.items.into_iter().enumerate().rev() {
            match f(acc, &[index], item) {
                ControlFlow::Continue(next) => acc = next,
                ControlFlow::Break(done) => return ControlFlow::Break(done),
            }
        }
        ControlFlow::Continue(acc)
    }
}

#[test]
fn scatter_rejects_a_different_shape() {
    let placement = LaneLayout::try_new(4, 1).unwrap();
    let mut dst = [0_u32; 4];

    let err = LaneIter::new(vec![10, 20, 30]).try_scatter_into(&mut dst, &placement);

    assert_eq!(err, Err(CollectError::ShapeMismatch));
}

#[test]
fn initialized_scatter_accepts_sparse_placement_and_preserves_holes() {
    let placement = LaneLayout::try_new(3, 2).unwrap();
    let mut dst = [0, 1, 2, 3, 4];

    LaneIter::new(vec![10, 20, 30])
        .try_scatter_into(&mut dst, &placement)
        .unwrap();

    assert_eq!(dst, [10, 1, 20, 3, 30]);
}

#[test]
fn initialized_scatter_rejects_overlapping_placement_before_writing() {
    let placement = LaneLayout::try_new(3, 0).unwrap();
    let mut dst = [1, 2, 3];

    let err = LaneIter::new(vec![10, 20, 30]).try_scatter_into(&mut dst, &placement);

    assert_eq!(err, Err(CollectError::InvalidPlacement));
    assert_eq!(dst, [1, 2, 3]);
}

#[test]
fn initialized_scatter_rejects_out_of_bounds_placement_before_writing() {
    let placement = LaneLayout::try_new(3, 2).unwrap();
    let mut dst = [1, 2, 3, 4];

    let err = LaneIter::new(vec![10, 20, 30]).try_scatter_into(&mut dst, &placement);

    assert_eq!(err, Err(CollectError::InvalidPlacement));
    assert_eq!(dst, [1, 2, 3, 4]);
}

#[test]
fn initialized_scatter_rejects_negative_offsets_before_writing() {
    let placement = LaneLayout::try_new(3, -1).unwrap();
    let mut dst = [1, 2, 3];

    let err = LaneIter::new(vec![10, 20, 30]).try_scatter_into(&mut dst, &placement);

    assert_eq!(err, Err(CollectError::InvalidPlacement));
    assert_eq!(dst, [1, 2, 3]);
}

#[test]
fn initialized_scatter_accepts_an_empty_shape() {
    let placement = LaneLayout::try_new(0, isize::MAX).unwrap();
    let mut dst = [1];

    LaneIter::new(Vec::new())
        .try_scatter_into(&mut dst, &placement)
        .unwrap();

    assert_eq!(dst, [1]);
}

#[test]
fn scatter_initializes_uninitialized_output() {
    let placement = DensePlacement::try_new(LaneLayout::try_new(6, 1).unwrap()).unwrap();
    let mut dst = [const { MaybeUninit::<u32>::uninit() }; 6];

    let init = LaneIter::new(vec![0, 1, 2, 10, 11, 12])
        .try_scatter_into_uninit(&mut dst, &placement)
        .unwrap();

    assert_eq!(init, &[0, 1, 2, 10, 11, 12]);
}
