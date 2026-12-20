use std::collections::HashSet;

use hegel::{TestCase, generators as gs};
#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{
    AxisSelection, Broadcast, CoBroadcastTo, IndexAxis, IndexSpace, InsertAxis, InvertAxis, Layout,
    MergeAxes, Order, ReorderAxes, Reshape, SelectAxis, Shape, ShapeN, SliceAxis, SplitAt,
    StepAxis,
};
#[cfg(feature = "alloc")]
use nd_strided::StridesDyn;
use nd_strided::{Strided, StridedLayout, Strides, StridesN};

struct RowMajorIndices<'a, const N: usize> {
    shape: &'a ShapeN<N>,
    next: Option<[usize; N]>,
}

impl<'a, const N: usize> RowMajorIndices<'a, N> {
    fn new(shape: &'a ShapeN<N>) -> Self {
        let next = shape
            .as_array()
            .iter()
            .all(|len| *len > 0)
            .then_some([0; N]);
        Self { shape, next }
    }
}

impl<const N: usize> Iterator for RowMajorIndices<'_, N> {
    type Item = [usize; N];

    fn next(&mut self) -> Option<Self::Item> {
        let current = self.next?;
        let mut following = current;
        let mut advanced = false;
        for (value, len) in following
            .iter_mut()
            .rev()
            .zip(self.shape.as_array().iter().rev())
        {
            if let Some(incremented) = value.checked_add(1)
                && incremented < *len
            {
                *value = incremented;
                advanced = true;
                break;
            }
            *value = 0;
        }
        self.next = advanced.then_some(following);
        Some(current)
    }
}

fn small_shape(tc: &TestCase) -> ShapeN<2> {
    ShapeN::new(tc.draw(gs::arrays(gs::integers::<usize>().max_value(3))))
}

fn small_strides(tc: &TestCase) -> [isize; 2] {
    tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ))
}

fn reversed<T, const N: usize>(mut values: [T; N]) -> [T; N] {
    values.reverse();
    values
}

#[hegel::test]
fn offset_matches_affine_formula(tc: TestCase) {
    let shape = small_shape(&tc);
    tc.assume(shape.iter_lens().all(|len| len > 0));
    let strides = small_strides(&tc);
    let index: [usize; 2] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(2)));
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        tc.assume(layout.contains(&index));
        let [x, y] = index;
        let [x_stride, y_stride] = strides;
        let expected = x.cast_signed() * x_stride + y.cast_signed() * y_stride;

        assert_eq!(layout.offset(&index), Some(expected));
        assert_eq!(layout.offset_unchecked(&index), expected);
    }
}

#[hegel::test]
fn invalid_indices_have_no_offset(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let index: [usize; 2] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(5)));
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        tc.assume(!layout.contains(&index));
        assert_eq!(layout.offset(&index), None);
    }
}

#[hegel::test]
fn reverse_axes_preserves_layout_algebra(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let reversed_layout = layout.reverse_axes();
        assert_eq!(
            reversed_layout.shape().as_array(),
            &reversed(shape.into_array())
        );
        assert_eq!(reversed_layout.strides().as_array(), &reversed(strides));
        assert_eq!(reversed_layout.offset_bounds(), layout.offset_bounds());
        assert_eq!(reversed_layout.is_unique(), layout.is_unique());
        assert_eq!(reversed_layout.reverse_axes(), layout);

        for index in RowMajorIndices::new(reversed_layout.shape()) {
            let original_index = reversed(index);
            assert_eq!(
                reversed_layout.offset(&index),
                layout.offset(&original_index)
            );
        }
    }
}

#[hegel::test]
fn swap_axes_preserves_layout_algebra(tc: TestCase) {
    let shape = ShapeN::new(tc.draw(gs::arrays::<_, _, 3>(gs::integers::<usize>().max_value(3))));
    let strides = StridesN::new(tc.draw(gs::arrays::<_, _, 3>(
        gs::integers::<isize>().min_value(-3).max_value(3),
    )));
    let first = tc.draw(gs::integers::<usize>().max_value(2));
    let second = tc.draw(gs::integers::<usize>().max_value(2));
    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };

    let Some(swapped) = layout.swap_axes(first, second) else {
        unreachable!()
    };
    assert_eq!(swapped.offset_bounds(), layout.offset_bounds());
    assert_eq!(swapped.is_unique(), layout.is_unique());
    assert_eq!(swapped.swap_axes(first, second), Some(layout));

    for index in RowMajorIndices::new(swapped.shape()) {
        let mut original_index = index;
        original_index.swap(first, second);
        assert_eq!(swapped.offset(&index), layout.offset(&original_index));
    }
}

#[hegel::test]
fn permute_axes_preserves_layout_algebra(tc: TestCase) {
    let permutations: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let shape = ShapeN::new(tc.draw(gs::arrays::<_, _, 3>(gs::integers::<usize>().max_value(3))));
    let strides = StridesN::new(tc.draw(gs::arrays::<_, _, 3>(
        gs::integers::<isize>().min_value(-3).max_value(3),
    )));
    let perm_index = tc.draw(gs::integers::<usize>().max_value(5));
    let Some(&order) = permutations.get(perm_index) else {
        unreachable!()
    };
    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };

    let Some(permuted) = layout.permute_axes(&order) else {
        unreachable!()
    };
    assert_eq!(permuted.offset_bounds(), layout.offset_bounds());
    assert_eq!(permuted.is_unique(), layout.is_unique());

    for index in RowMajorIndices::new(permuted.shape()) {
        let mut original_index = [0_usize; 3];
        for (new_axis, &old_axis) in order.iter().enumerate() {
            let Some(&coord) = index.get(new_axis) else {
                unreachable!()
            };
            if let Some(slot) = original_index.get_mut(old_axis) {
                *slot = coord;
            }
        }
        assert_eq!(permuted.offset(&index), layout.offset(&original_index));
    }

    if order == [2, 1, 0] {
        assert_eq!(permuted, layout.reverse_axes());
    }
}

#[hegel::test]
fn offsets_match_checked_index_offsets(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let mut expected = Vec::new();
        for index in RowMajorIndices::new(layout.shape()) {
            let Some(offset) = layout.offset(&index) else {
                unreachable!()
            };
            expected.push(offset);
        }

        let collected: Vec<isize> = layout.offsets(Order::RowMajor).collect();
        assert_eq!(collected, expected);

        let folded = layout
            .offsets(Order::RowMajor)
            .fold(Vec::new(), |mut offsets, offset| {
                offsets.push(offset);
                offsets
            });
        assert_eq!(folded, expected);
    }
}

#[hegel::test]
fn offset_bounds_match_enumerated_offsets(tc: TestCase) {
    let shape = small_shape(&tc);
    tc.assume(shape.iter_lens().all(|len| len > 0));
    let strides = small_strides(&tc);
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let mut enumerated_bounds: Option<(isize, isize)> = None;
        for index in RowMajorIndices::new(layout.shape()) {
            let offset = layout.offset(&index);
            assert!(offset.is_some());
            if let Some(offset) = offset {
                enumerated_bounds = match enumerated_bounds {
                    Some((min, max)) => Some((min.min(offset), max.max(offset))),
                    None => Some((offset, offset)),
                };
            }
        }

        assert_eq!(layout.offset_bounds(), enumerated_bounds);
        if let Some((min, max)) = layout.offset_bounds() {
            for index in RowMajorIndices::new(layout.shape()) {
                let offset = layout.offset(&index);
                assert!(offset.is_some());
                if let Some(offset) = offset {
                    assert!(min <= offset && offset <= max);
                }
            }
        }
    }
}

#[hegel::test]
fn reported_uniqueness_implies_no_aliasing(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout
        && layout.is_unique()
    {
        let offsets: Vec<isize> = RowMajorIndices::new(layout.shape())
            .filter_map(|index| layout.offset(&index))
            .collect();
        let unique: HashSet<isize> = offsets.iter().copied().collect();
        assert_eq!(unique.len(), offsets.len());
    }
}

#[test]
fn uniqueness_accepts_strictly_separated_strides() {
    let cases = [
        ([2, 3], [3, 1]),
        ([2, 3], [1, 2]),
        ([2, 3], [4, 1]),
        ([2, 3], [5, 2]),
        ([2, 3], [-3, -1]),
        ([1, 3], [0, 1]),
    ];

    for (shape, strides) in cases {
        let layout = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides));
        assert!(layout.is_some());
        if let Some(layout) = layout {
            assert!(layout.is_unique());
        }
    }
}

#[test]
fn uniqueness_rejects_overlapping_strides() {
    let cases = [
        ([2, 3], [0, 1]),
        ([2, 3], [2, 1]),
        ([2, 2], [1, 1]),
        ([2, 3], [-2, 1]),
    ];

    for (shape, strides) in cases {
        let layout = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides));
        assert!(layout.is_some());
        if let Some(layout) = layout {
            assert!(!layout.is_unique());
        }
    }
}

#[test]
fn uniqueness_can_be_conservative() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 2]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert!(!layout.is_unique());
        let offsets: Vec<isize> = RowMajorIndices::new(layout.shape())
            .filter_map(|index| layout.offset(&index))
            .collect();
        let unique: HashSet<isize> = offsets.iter().copied().collect();
        assert_eq!(unique.len(), offsets.len());
    }
}

#[test]
fn uniqueness_handles_boundary_stride_magnitudes() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 2]), StridesN::new([isize::MIN, 1]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert!(layout.is_unique());
    }
}

#[test]
fn empty_layout_has_no_bounds_or_indices() {
    let layout =
        StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([isize::MIN, isize::MAX]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.offset_bounds(), None);
        assert_eq!(RowMajorIndices::new(layout.shape()).count(), 0);
        assert_eq!(layout.offset(&[0, 0]), None);
        assert!(layout.is_unique());
    }
}

#[test]
fn rank_zero_layout_has_zero_offset() {
    let layout = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.offset_bounds(), Some((0, 0)));
        assert_eq!(layout.offset(&[]), Some(0));
        assert_eq!(layout.offset_unchecked(&[]), 0);
        assert!(layout.is_unique());
    }
}

#[test]
fn negative_strides_have_signed_bounds() {
    let layout = StridedLayout::try_new(ShapeN::new([3, 2]), StridesN::new([-2, 1]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.offset_bounds(), Some((-4, 1)));
        assert_eq!(layout.offset(&[2, 1]), Some(-3));
    }
}

#[test]
fn construction_rejects_offset_overflow() {
    assert_eq!(
        StridedLayout::try_new(ShapeN::new([3]), StridesN::new([isize::MAX])).map(|_| ()),
        None
    );
    assert_eq!(
        StridedLayout::try_new(ShapeN::new([2, 2]), StridesN::new([isize::MAX, isize::MAX]))
            .map(|_| ()),
        None
    );
    assert_eq!(
        StridedLayout::try_new(ShapeN::new([2, 2]), StridesN::new([isize::MIN, isize::MIN]))
            .map(|_| ()),
        None
    );
}

#[test]
fn construction_accepts_boundary_strides() {
    let positive = StridedLayout::try_new(ShapeN::new([2]), StridesN::new([isize::MAX]));
    let negative = StridedLayout::try_new(ShapeN::new([2]), StridesN::new([isize::MIN]));

    assert!(positive.is_some());
    assert!(negative.is_some());
    if let Some(layout) = positive {
        assert_eq!(layout.offset_bounds(), Some((0, isize::MAX)));
    }
    if let Some(layout) = negative {
        assert_eq!(layout.offset_bounds(), Some((isize::MIN, 0)));
    }
}

#[hegel::test]
fn forward_contiguous_len_means_offsets_are_ordinals(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout
        && let Some(len) = layout.forward_contiguous_len()
    {
        assert_eq!(len, RowMajorIndices::new(layout.shape()).count());
        let expected: Vec<isize> = (0..len).map(usize::cast_signed).collect();
        assert_eq!(
            layout.offsets(Order::RowMajor).collect::<Vec<_>>(),
            expected
        );
    }
}

#[test]
fn forward_contiguous_len_handles_inert_unit_axes() {
    let cases: [([usize; 2], [isize; 2], Option<usize>); 6] = [
        ([1, 3], [99, 1], Some(3)),
        ([2, 1], [1, 99], Some(2)),
        ([1, 1], [99, -99], Some(1)),
        ([2, 3], [3, 1], Some(6)),
        ([2, 3], [256, 1], None),
        ([2, 3], [-3, -1], None),
    ];

    for (shape, strides, expected) in cases {
        let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides))
        else {
            unreachable!()
        };
        assert_eq!(layout.forward_contiguous_len(), expected);
    }
}

#[test]
fn forward_contiguous_len_handles_empty_and_rank_zero_layouts() {
    let empty = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([5, 7]));
    assert!(empty.is_some());
    if let Some(empty) = empty {
        assert_eq!(empty.forward_contiguous_len(), Some(0));
    }

    let rank_zero = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([]));
    assert!(rank_zero.is_some());
    if let Some(rank_zero) = rank_zero {
        assert_eq!(rank_zero.forward_contiguous_len(), Some(1));
    }
}

#[test]
fn offsets_fold_after_partial_iteration() {
    let cases = [
        ([2, 3], [3, 1]),
        ([2, 3], [1, 3]),
        ([2, 3], [-3, -1]),
        ([2, 3], [0, 1]),
        ([2, 3], [5, 0]),
    ];

    for (shape, strides) in cases {
        let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides))
        else {
            unreachable!()
        };
        let all: Vec<isize> = layout.offsets(Order::RowMajor).collect();
        for skip in 0..=all.len() {
            let mut offsets = layout.offsets(Order::RowMajor);
            for _ in 0..skip {
                offsets.next();
            }
            let folded = offsets.fold(Vec::new(), |mut remaining, offset| {
                remaining.push(offset);
                remaining
            });
            let expected: Vec<isize> = all.iter().skip(skip).copied().collect();
            assert_eq!(folded, expected);
        }
    }
}

#[test]
fn rank_zero_offsets_iterate_once() {
    let layout = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.offsets(Order::RowMajor).collect::<Vec<_>>(), [0]);
        assert_eq!(
            layout
                .offsets(Order::RowMajor)
                .fold(0, |count, _| count + 1),
            1
        );
    }
}

#[test]
fn reverse_axes_reverses_empty_layout_geometry() {
    let layout = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([5, 7]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let reversed_layout = layout.reverse_axes();
        assert_eq!(reversed_layout.shape().as_array(), &[3, 0]);
        assert_eq!(reversed_layout.strides().as_array(), &[7, 5]);
        assert_eq!(reversed_layout.offset_bounds(), None);
        assert_eq!(RowMajorIndices::new(reversed_layout.shape()).count(), 0);
        assert_eq!(reversed_layout.reverse_axes(), layout);
    }
}

#[test]
fn reverse_axes_is_identity_for_rank_zero() {
    let layout = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.reverse_axes(), layout);
    }
}

#[hegel::test]
fn invert_axis_preserves_absolute_positions(tc: TestCase) {
    let shape = small_shape(&tc);
    tc.assume(shape.iter_lens().all(|len| len > 0));
    let strides = small_strides(&tc);
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let inverted = layout.axis(axis).and_then(AxisSelection::invert);
        assert!(inverted.is_some());
        if let Some(inverted) = inverted {
            let (inverted, translation) = inverted;
            assert_eq!(inverted.shape().as_array(), shape.as_array());
            assert_eq!(inverted.is_unique(), layout.is_unique());

            let Some(axis_len) = shape.axis_len(axis) else {
                unreachable!()
            };
            let mut enumerated_bounds: Option<(isize, isize)> = None;
            for index in RowMajorIndices::new(inverted.shape()) {
                let mut original_index = index;
                if let Some(coord) = original_index.get_mut(axis) {
                    *coord = axis_len - 1 - *coord;
                }

                let inverted_offset = inverted.offset(&index);
                let original_offset = layout.offset(&original_index);
                assert!(inverted_offset.is_some());
                assert!(original_offset.is_some());
                if let (Some(inverted_offset), Some(original_offset)) =
                    (inverted_offset, original_offset)
                {
                    assert_eq!(translation + inverted_offset, original_offset);
                    enumerated_bounds = match enumerated_bounds {
                        Some((min, max)) => {
                            Some((min.min(inverted_offset), max.max(inverted_offset)))
                        }
                        None => Some((inverted_offset, inverted_offset)),
                    };
                }
            }
            assert_eq!(inverted.offset_bounds(), enumerated_bounds);

            let twice = inverted.axis(axis).and_then(AxisSelection::invert);
            assert!(twice.is_some());
            if let Some((twice, reverse_translation)) = twice {
                assert_eq!(twice, layout);
                assert_eq!(translation + reverse_translation, 0);
            }
        }
    }
}

#[hegel::test]
fn reverse_and_invert_obey_permutation_algebra(tc: TestCase) {
    let shape = small_shape(&tc);
    tc.assume(shape.iter_lens().all(|len| len > 0));
    let strides = small_strides(&tc);
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let layout = StridedLayout::try_new(shape, StridesN::new(strides));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let invert_after_reverse = layout
            .reverse_axes()
            .axis(axis)
            .and_then(AxisSelection::invert);

        let invert_before_reverse = layout
            .axis(1 - axis)
            .and_then(AxisSelection::invert)
            .map(|(inverted, translation)| (inverted.reverse_axes(), translation));

        assert_eq!(invert_after_reverse, invert_before_reverse);
    }
}

#[hegel::test]
fn slice_and_step_axis_preserve_absolute_positions_and_bounds(tc: TestCase) {
    let shape = ShapeN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<usize>().min_value(1).max_value(5),
    )));
    let strides = StridesN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<isize>().min_value(-4).max_value(4),
    )));
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let Some(axis_len) = shape.axis_len(axis) else {
        unreachable!()
    };
    let start = tc.draw(gs::integers::<usize>().max_value(axis_len));
    let end = tc.draw(gs::integers::<usize>().min_value(start).max_value(axis_len));
    let step = tc.draw(gs::integers::<isize>().min_value(-3).max_value(3));
    tc.assume(step != 0);

    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };
    let Some((sliced, slice_translation)) = layout.axis(axis).and_then(|sel| sel.slice(start..end))
    else {
        unreachable!()
    };
    let Some((stepped, step_translation)) = sliced.axis(axis).and_then(|sel| sel.step(step)) else {
        unreachable!()
    };
    let total_translation = slice_translation + step_translation;

    let mut enumerated_bounds: Option<(isize, isize)> = None;
    for index in RowMajorIndices::new(stepped.shape()) {
        let Some(&coord) = index.get(axis) else {
            unreachable!()
        };
        let mut original_index = index;
        let orig_coord = if step > 0 {
            start + coord * step.unsigned_abs()
        } else {
            end - 1 - coord * step.unsigned_abs()
        };
        if let Some(slot) = original_index.get_mut(axis) {
            *slot = orig_coord;
        }

        let Some(stepped_offset) = stepped.offset(&index) else {
            unreachable!()
        };
        let Some(original_offset) = layout.offset(&original_index) else {
            unreachable!()
        };
        assert_eq!(total_translation + stepped_offset, original_offset);

        enumerated_bounds = match enumerated_bounds {
            Some((min, max)) => Some((min.min(stepped_offset), max.max(stepped_offset))),
            None => Some((stepped_offset, stepped_offset)),
        };
    }
    assert_eq!(stepped.offset_bounds(), enumerated_bounds);
}

#[hegel::test]
fn signed_range_slice_matches_unsigned_slice(tc: TestCase) {
    let shape = ShapeN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<usize>().min_value(1).max_value(5),
    )));
    let strides = StridesN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<isize>().min_value(-4).max_value(4),
    )));
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let Some(axis_len) = shape.axis_len(axis) else {
        unreachable!()
    };
    let start = tc.draw(gs::integers::<usize>().max_value(axis_len));
    let end = tc.draw(gs::integers::<usize>().min_value(start).max_value(axis_len));

    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };
    let len_isize = axis_len.cast_signed();
    let neg_start = start.cast_signed() - len_isize;
    let neg_end = end.cast_signed() - len_isize;

    if start < axis_len && end < axis_len {
        assert_eq!(
            layout.slice_axis(axis, neg_start..neg_end),
            layout.slice_axis(axis, start..end)
        );
    }
    if start < axis_len {
        assert_eq!(
            layout.slice_axis(axis, neg_start..),
            layout.slice_axis(axis, start..)
        );
    }
    if end < axis_len {
        assert_eq!(
            layout.slice_axis(axis, ..neg_end),
            layout.slice_axis(axis, ..end)
        );
    }
    assert_eq!(layout.slice_axis(axis, ..), Some((layout, 0)));
    if end > start {
        assert_eq!(
            layout.slice_axis(axis, start..=(end - 1)),
            layout.slice_axis(axis, start..end)
        );
        if start < axis_len {
            assert_eq!(
                layout.slice_axis(axis, neg_start..=(neg_end - 1)),
                layout.slice_axis(axis, start..end)
            );
        }
    }
    if end > 0 {
        assert_eq!(
            layout.slice_axis(axis, ..=(end - 1)),
            layout.slice_axis(axis, ..end)
        );
        assert_eq!(
            layout.slice_axis(axis, ..=(neg_end - 1)),
            layout.slice_axis(axis, ..end)
        );
    }
}

#[hegel::test]
fn step_negative_one_matches_invert_axis(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let Some(layout) = StridedLayout::try_new(shape, StridesN::new(strides)) else {
        unreachable!()
    };

    assert_eq!(layout.step_axis(axis, -1), layout.invert_axis(axis));
}

#[hegel::test]
fn split_at_partitions_axis_with_exact_bounds(tc: TestCase) {
    let shape = ShapeN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<usize>().min_value(1).max_value(5),
    )));
    let strides = StridesN::new(tc.draw(gs::arrays::<_, _, 2>(
        gs::integers::<isize>().min_value(-4).max_value(4),
    )));
    let axis = tc.draw(gs::integers::<usize>().max_value(1));
    let Some(axis_len) = shape.axis_len(axis) else {
        unreachable!()
    };
    let split = tc.draw(gs::integers::<usize>().max_value(axis_len));
    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };

    let Some(split_layouts) = layout.axis(axis).and_then(|sel| sel.split_at(split)) else {
        unreachable!()
    };
    let (left, right, right_translation) = split_layouts.into_parts();

    assert_eq!(left.shape().axis_len(axis), Some(split));
    assert_eq!(right.shape().axis_len(axis), Some(axis_len - split));

    for index in RowMajorIndices::new(left.shape()) {
        assert_eq!(left.offset(&index), layout.offset(&index));
    }

    for index in RowMajorIndices::new(right.shape()) {
        let mut original_index = index;
        if let Some(coord) = original_index.get_mut(axis) {
            *coord += split;
        }
        let Some(right_offset) = right.offset(&index) else {
            unreachable!()
        };
        assert_eq!(
            Some(right_translation + right_offset),
            layout.offset(&original_index)
        );
    }
}

#[cfg(feature = "alloc")]
#[hegel::test]
fn dynamic_strided_layout_matches_fixed_rank(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let Some(fixed) = StridedLayout::try_new(shape, StridesN::new(strides)) else {
        unreachable!()
    };
    let Some(dynamic) =
        StridedLayout::try_new(ShapeDyn::new(shape.as_slice()), StridesDyn::new(&strides))
    else {
        unreachable!()
    };

    assert_eq!(dynamic.offset_bounds(), fixed.offset_bounds());
    assert_eq!(dynamic.is_unique(), fixed.is_unique());
    assert_eq!(
        dynamic.forward_contiguous_len(),
        fixed.forward_contiguous_len()
    );
    assert_eq!(
        dynamic.offsets(Order::RowMajor).collect::<Vec<_>>(),
        fixed.offsets(Order::RowMajor).collect::<Vec<_>>()
    );
    assert_eq!(
        dynamic
            .offsets(Order::RowMajor)
            .fold(Vec::new(), |mut acc, off| {
                acc.push(off);
                acc
            }),
        fixed.offsets(Order::RowMajor).collect::<Vec<_>>()
    );

    for index in RowMajorIndices::new(fixed.shape()) {
        assert_eq!(dynamic.offset(&index), fixed.offset(&index));
        assert_eq!(
            dynamic.offset_unchecked(&index),
            fixed.offset_unchecked(&index)
        );
    }

    let reversed_dyn = dynamic.clone().reverse_axes();
    let reversed_fixed = fixed.reverse_axes();
    assert_eq!(
        reversed_dyn.shape().as_slice(),
        reversed_fixed.shape().as_slice()
    );
    assert_eq!(
        reversed_dyn.strides().as_slice(),
        reversed_fixed.strides().as_slice()
    );
}

#[cfg(feature = "alloc")]
#[test]
fn dynamic_strided_layout_rejects_mismatched_ranks() {
    assert!(StridedLayout::try_new(ShapeDyn::new(&[2, 3]), StridesDyn::new(&[1])).is_none());
}

fn reordered_bounds<L: ReorderAxes>(layout: L) -> Option<(isize, isize)> {
    layout.reverse_axes().offset_bounds()
}

#[test]
fn reorder_axes_preserves_layout_trait_without_extra_bounds() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), StridesN::new([12, 4, 1]))
    else {
        unreachable!()
    };
    assert_eq!(reordered_bounds(layout), Some((0, 23)));
    assert_eq!(layout.permute_axes(&[0, 0, 1]), None);
    assert_eq!(layout.permute_axes(&[0, 1]), None);
    assert_eq!(layout.permute_axes(&[0, 1, 3]), None);
    assert_eq!(layout.swap_axes(0, 3), None);

    #[cfg(feature = "alloc")]
    {
        let Some(dyn_layout) =
            StridedLayout::try_new(ShapeDyn::new(&[2, 3, 4]), StridesDyn::new(&[12, 4, 1]))
        else {
            unreachable!()
        };
        assert_eq!(reordered_bounds(dyn_layout), Some((0, 23)));
    }
}

#[test]
fn invert_axis_uses_fluent_axis_selection() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1]));
    assert!(layout.is_some());
    if let Some(layout) = layout {
        let inverted = layout.axis(1).and_then(AxisSelection::invert);
        assert!(inverted.is_some());
        if let Some(inverted) = inverted {
            let (inverted, translation) = inverted;
            assert_eq!(translation, 2);
            assert_eq!(inverted.strides().as_array(), &[3, -1]);
            assert_eq!(inverted.offset_bounds(), Some((-2, 3)));
            assert_eq!(inverted.offset(&[0, 0]), Some(0));
            assert_eq!(inverted.offset(&[1, 2]), Some(1));
        }
    }
}

#[test]
fn invalid_axes_cannot_be_selected() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1]));
    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert!(layout.axis(2).is_none());
    }
}

#[test]
fn invert_axis_rejects_out_of_range_axes() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1]));
    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert!(layout.invert_axis(2).is_none());
    }
}

#[test]
fn invert_axis_is_identity_for_unit_axes() {
    let layout = StridedLayout::try_new(ShapeN::new([1, 3]), StridesN::new([99, 1]));
    assert!(layout.is_some());
    if let Some(layout) = layout {
        let inverted = layout.axis(0).and_then(AxisSelection::invert);
        assert!(inverted.is_some());
        if let Some(inverted) = inverted {
            assert_eq!(inverted, (layout, 0));
        }
    }
}

#[test]
fn invert_axis_is_identity_for_empty_layouts() {
    let layout =
        StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([isize::MIN, isize::MAX]));
    assert!(layout.is_some());
    if let Some(layout) = layout {
        let inverted = layout.axis(1).and_then(AxisSelection::invert);
        assert!(inverted.is_some());
        if let Some(inverted) = inverted {
            assert_eq!(inverted, (layout, 0));
        }
    }
}

#[test]
fn slice_step_and_split_reject_invalid_inputs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let reversed_range = core::ops::Range {
        start: 3_usize,
        end: 2_usize,
    };
    let reversed_inclusive = core::ops::RangeInclusive::new(2_usize, 1_usize);
    assert_eq!(layout.slice_axis(1, 0_usize..4), None);
    assert_eq!(layout.slice_axis(1, reversed_range), None);
    assert_eq!(layout.slice_axis(1, reversed_inclusive), None);
    assert_eq!(layout.slice_axis(1, ..=-4_isize), None);
    assert_eq!(layout.slice_axis(1, -4_isize..), None);
    assert_eq!(layout.slice_axis(2, ..), None);
    assert_eq!(layout.step_axis(1, 0), None);
    assert_eq!(layout.step_axis(2, 1), None);
    assert_eq!(layout.split_at(1, 4), None);
    assert_eq!(layout.split_at(2, 0), None);
}

#[test]
fn constructor_accepts_strided_metadata() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1]));

    assert!(layout.is_some());
    if let Some(layout) = layout {
        assert_eq!(layout.strides().as_array(), &[3, 1]);
    }
}

#[hegel::test]
fn index_axis_preserves_absolute_positions_and_bounds(tc: TestCase) {
    let lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)));
    let strides: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-4).max_value(4),
    ));
    let axis = tc.draw(gs::integers::<usize>().max_value(2));
    let Some(layout) = StridedLayout::try_new(ShapeN::new(lengths), StridesN::new(strides)) else {
        unreachable!()
    };

    let Some(axis_len) = layout.shape().axis_len(axis) else {
        unreachable!()
    };
    if axis_len == 0 {
        assert_eq!(layout.index_axis(axis, 0), None);
        return;
    }

    let coord = tc.draw(gs::integers::<usize>().max_value(axis_len - 1));
    let Some((indexed, translation)) = layout.index_axis(axis, coord) else {
        unreachable!()
    };
    assert_eq!(
        layout.axis(axis).and_then(|sel| sel.index(coord)),
        Some((indexed, translation))
    );

    let Some(rebuilt) = StridedLayout::try_new(*indexed.shape(), *indexed.strides()) else {
        unreachable!()
    };
    assert_eq!(indexed.offset_bounds(), rebuilt.offset_bounds());

    for sub_index in RowMajorIndices::new(indexed.shape()) {
        let mut full_index = [0; 3];
        let mut sub_pos = 0;
        for (i, slot) in full_index.iter_mut().enumerate() {
            if i == axis {
                *slot = coord;
            } else {
                *slot = sub_index[sub_pos];
                sub_pos += 1;
            }
        }
        let Some(sub_offset) = indexed.offset(&sub_index) else {
            unreachable!()
        };
        assert_eq!(Some(translation + sub_offset), layout.offset(&full_index));
    }

    #[cfg(feature = "alloc")]
    {
        let Some((dyn_indexed, dyn_translation)) = layout.into_dyn().index_axis(axis, coord) else {
            unreachable!()
        };
        assert_eq!(dyn_translation, translation);
        assert_eq!(dyn_indexed.try_into_fixed::<2>(), Some(indexed));
    }
}

#[hegel::test]
fn insert_axis_preserves_offsets_and_round_trips_with_index_axis(tc: TestCase) {
    let shape = small_shape(&tc);
    let strides = small_strides(&tc);
    let axis = tc.draw(gs::integers::<usize>().max_value(2));
    let Some(layout) = StridedLayout::try_new(shape, StridesN::new(strides)) else {
        unreachable!()
    };

    let Some(inserted) = layout.insert_axis(axis) else {
        unreachable!()
    };
    assert_eq!(inserted.shape().axis_len(axis), Some(1));
    assert_eq!(inserted.strides().axis_stride(axis), Some(0));
    assert_eq!(inserted.offset_bounds(), layout.offset_bounds());
    assert_eq!(
        inserted.offsets(Order::RowMajor).collect::<Vec<_>>(),
        layout.offsets(Order::RowMajor).collect::<Vec<_>>()
    );
    assert_eq!(inserted.index_axis(axis, 0), Some((layout, 0)));

    #[cfg(feature = "alloc")]
    {
        let Some(dyn_inserted) = layout.into_dyn().insert_axis(axis) else {
            unreachable!()
        };
        assert_eq!(dyn_inserted.try_into_fixed::<3>(), Some(inserted));
    }
}

#[hegel::test]
fn merge_axes_preserves_offsets_when_compatible(tc: TestCase) {
    let len0 = tc.draw(gs::integers::<usize>().max_value(4));
    let len1 = tc.draw(gs::integers::<usize>().max_value(4));
    let len2 = tc.draw(gs::integers::<usize>().max_value(4));
    let base_stride = tc.draw(gs::integers::<isize>().min_value(-3).max_value(3));
    let outer_stride = tc.draw(gs::integers::<isize>().min_value(-12).max_value(12));

    let stride1 = isize::try_from(len2).unwrap_or(0) * base_stride;
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([len0, len1, len2]),
        StridesN::new([outer_stride, stride1, base_stride]),
    ) else {
        unreachable!()
    };

    let Some(merged) = layout.merge_axes(1, 2) else {
        unreachable!()
    };
    assert_eq!(
        layout.axis(1).and_then(|sel| sel.merge_into(2)),
        Some(merged)
    );
    assert_eq!(merged.shape().as_array(), &[len0, len1 * len2]);
    assert_eq!(merged.offset_bounds(), layout.offset_bounds());
    assert_eq!(
        merged.offsets(Order::RowMajor).collect::<Vec<_>>(),
        layout.offsets(Order::RowMajor).collect::<Vec<_>>()
    );

    #[cfg(feature = "alloc")]
    {
        let Some(dyn_merged) = layout.into_dyn().merge_axes(1, 2) else {
            unreachable!()
        };
        assert_eq!(dyn_merged.try_into_fixed::<2>(), Some(merged));
    }
}

#[hegel::test]
fn broadcast_preserves_aligned_offsets_and_bounds(tc: TestCase) {
    let mut middle: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)));
    let target = ShapeN::new(middle);
    for len in &mut middle {
        if tc.draw(gs::booleans()) {
            *len = 1;
        }
    }
    let [_, m, n] = middle;
    let src_lengths = [m, n].map(|len| if tc.draw(gs::booleans()) { 1 } else { len });
    let middle = ShapeN::new(middle);
    let src_strides: [isize; 2] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));

    let Some(layout) = StridedLayout::try_new(ShapeN::new(src_lengths), StridesN::new(src_strides))
    else {
        unreachable!()
    };
    let Some(broadcasted) = layout.broadcast_to(target) else {
        unreachable!()
    };
    assert_eq!(layout.broadcast_to(*layout.shape()), Some(layout));
    assert_eq!(
        layout
            .broadcast_to(middle)
            .and_then(|view| view.broadcast_to(target)),
        Some(broadcasted),
    );

    let Some(rebuilt) = StridedLayout::try_new(*broadcasted.shape(), *broadcasted.strides()) else {
        unreachable!()
    };
    assert_eq!(broadcasted.offset_bounds(), rebuilt.offset_bounds());

    for idx in RowMajorIndices::new(broadcasted.shape()) {
        let src_idx = [
            if src_lengths[0] == 1 { 0 } else { idx[1] },
            if src_lengths[1] == 1 { 0 } else { idx[2] },
        ];
        assert_eq!(broadcasted.offset(&idx), layout.offset(&src_idx));
    }
    if target.size().is_some_and(|size| size != 0) {
        assert_eq!(
            broadcasted.offsets(Order::RowMajor).collect::<HashSet<_>>(),
            layout.offsets(Order::RowMajor).collect::<HashSet<_>>(),
        );
    }

    #[cfg(feature = "alloc")]
    {
        let expected = Some(broadcasted.into_dyn());
        assert_eq!(layout.broadcast_to(target.into_dyn()), expected);
        assert_eq!(
            layout
                .into_dyn()
                .broadcast_to(target)
                .map(StridedLayout::into_dyn),
            expected
        );
        assert_eq!(layout.into_dyn().broadcast_to(target.into_dyn()), expected);
        let Some(view) = expected else { unreachable!() };
        let mut actual = view.fold_unordered_runs(Vec::new(), |mut offsets, start, len, stride| {
            offsets.extend((0..len).map(|i| start + i.cast_signed() * stride));
            offsets
        });
        let mut reference = broadcasted.offsets(Order::RowMajor).collect::<Vec<_>>();
        actual.sort_unstable();
        reference.sort_unstable();
        assert_eq!(actual, reference);
    }
}

#[hegel::test]
fn broadcast_domain_agrees_with_co_broadcast(tc: TestCase) {
    let source: [usize; 2] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)));
    let target: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)));
    let source = ShapeN::new(source);
    let target = ShapeN::new(target);
    let Some(layout) = StridedLayout::try_new(source, StridesN::new([-4, 1])) else {
        unreachable!()
    };
    assert_eq!(
        layout.broadcast_to(target).is_some(),
        source.co_broadcast_to(&target) == Some(target),
    );
}

#[hegel::test]
fn reshape_preserves_offset_sequence_and_bounds(tc: TestCase) {
    let a = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let b = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let c = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let d = tc.draw(gs::integers::<usize>().min_value(1).max_value(3));
    let inner_stride = tc.draw(gs::integers::<isize>().min_value(-3).max_value(3));
    let outer_stride = tc.draw(gs::integers::<isize>().min_value(-20).max_value(20));

    let stride_c = inner_stride;
    let stride_b = isize::try_from(c * d).unwrap_or(0) * inner_stride;
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([a, b, c * d]),
        StridesN::new([outer_stride, stride_b, stride_c]),
    ) else {
        unreachable!()
    };

    let target = ShapeN::new([a, b * c, d]);
    let Some(reshaped) = layout.reshape(target) else {
        unreachable!()
    };
    assert_eq!(reshaped.offset_bounds(), layout.offset_bounds());
    assert_eq!(
        reshaped.offsets(Order::RowMajor).collect::<Vec<_>>(),
        layout.offsets(Order::RowMajor).collect::<Vec<_>>()
    );

    #[cfg(feature = "alloc")]
    {
        let Some(dyn_reshaped) = layout.into_dyn().reshape(ShapeDyn::new(target.as_array())) else {
            unreachable!()
        };
        assert_eq!(dyn_reshaped.try_into_fixed::<3>(), Some(reshaped));
    }
}

#[test]
fn rank_changing_edge_cases_and_rank_12_ceiling() {
    let Some(rank0) = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([])) else {
        unreachable!()
    };
    let Some(rank1) = rank0.insert_axis(0) else {
        unreachable!()
    };
    assert_eq!(rank1.shape().as_array(), &[1]);
    assert_eq!(rank1.index_axis(0, 0), Some((rank0, 0)));
    assert_eq!(rank1.reshape(ShapeN::<0>::new([])), Some(rank0));
    assert_eq!(
        rank0.reshape(ShapeN::new([1, 1])),
        StridedLayout::try_new(ShapeN::new([1, 1]), StridesN::new([0, 0]))
    );

    let Some(rank11) = StridedLayout::try_new(ShapeN::new([1; 11]), StridesN::new([0; 11])) else {
        unreachable!()
    };
    let Some(rank12) = rank11.insert_axis(11) else {
        unreachable!()
    };
    assert_eq!(rank12.shape().as_array(), &[1; 12]);
    assert_eq!(rank12.index_axis(11, 0), Some((rank11, 0)));
    assert_eq!(rank12.merge_axes(10, 11), Some(rank11));
    assert_eq!(rank11.insert_axis(12), None);

    let Some(non_contig) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([10, 1]))
    else {
        unreachable!()
    };
    assert_eq!(non_contig.merge_axes(0, 1), None);
    assert_eq!(non_contig.merge_axes(0, 0), None);
    assert_eq!(non_contig.reshape(ShapeN::new([6])), None);
    assert_eq!(non_contig.reshape(ShapeN::new([3, 2])), None);
    assert_eq!(non_contig.broadcast_to(ShapeN::new([2])), None);
    assert_eq!(non_contig.broadcast_to(ShapeN::new([4, 3])), None);

    let Some(empty) = StridedLayout::try_new(ShapeN::new([2, 0]), StridesN::new([5, 1])) else {
        unreachable!()
    };
    let Some(empty_reshaped) = empty.reshape(ShapeN::new([0, 3, 4])) else {
        unreachable!()
    };
    assert_eq!(empty_reshaped.offset_bounds(), None);
}

#[hegel::test]
fn contiguous_layout_constructors_match_try_new(tc: TestCase) {
    let lens: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(8)));
    let shape = ShapeN::new(lens);

    for order in [Order::RowMajor, Order::ColMajor] {
        let Some(layout) = nd_strided::StridedLayoutN::contiguous(lens, order) else {
            unreachable!()
        };
        let expected = StridesN::contiguous(&shape, order)
            .and_then(|strides| StridedLayout::try_new(shape, strides));
        assert_eq!(Some(layout), expected);
        assert!(layout.is_unique());

        if order == Order::RowMajor {
            assert_eq!(nd_strided::StridedLayoutN::row_major(shape), Some(layout));
            assert_eq!(layout.forward_contiguous_len(), shape.size());
        } else {
            assert_eq!(nd_strided::StridedLayoutN::col_major(shape), Some(layout));
            let rev_lens = [lens[3], lens[2], lens[1], lens[0]];
            let Some(rev_row) = nd_strided::StridedLayoutN::row_major(rev_lens) else {
                unreachable!()
            };
            assert_eq!(layout.reverse_axes(), rev_row);
        }

        #[cfg(feature = "alloc")]
        {
            let Some(dyn_layout) = nd_strided::StridedLayoutDyn::contiguous(lens, order) else {
                unreachable!()
            };
            assert_eq!(dyn_layout.clone().try_into_fixed::<4>(), Some(layout));
            assert_eq!(
                nd_strided::StridedLayoutDyn::contiguous(lens.as_slice(), order),
                Some(dyn_layout)
            );
        }
    }
}

#[test]
fn contiguous_layout_boundary_and_overflow_cases() {
    let Some(r0) = nd_strided::StridedLayoutN::row_major([]) else {
        unreachable!()
    };
    assert_eq!(r0.offset_bounds(), Some((0, 0)));
    assert_eq!(nd_strided::StridedLayoutN::col_major([]), Some(r0));

    let half_max = (isize::MAX as usize / 2) + 1;
    let Some(boundary_row) = nd_strided::StridedLayoutN::row_major([2, half_max]) else {
        unreachable!()
    };
    assert_eq!(boundary_row.offset_bounds(), Some((0, isize::MAX)));
    assert_eq!(
        nd_strided::StridedLayoutN::row_major([2, half_max + 1]),
        None
    );
    assert_eq!(nd_strided::StridedLayoutN::row_major([usize::MAX]), None);

    let Some(boundary_col) = nd_strided::StridedLayoutN::col_major([half_max, 2]) else {
        unreachable!()
    };
    assert_eq!(boundary_col.offset_bounds(), Some((0, isize::MAX)));
    assert_eq!(
        nd_strided::StridedLayoutN::col_major([half_max + 1, 2]),
        None
    );

    let Some(empty) = nd_strided::StridedLayoutN::row_major([0, 3]) else {
        unreachable!()
    };
    assert_eq!(empty.offset_bounds(), None);
    assert_eq!(empty.strides().as_array(), &[3, 1]);
}
