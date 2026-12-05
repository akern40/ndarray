use hegel::{TestCase, generators as gs};
use nd_core::ArrayBase;
use nd_layout::ShapeN;
use nd_strided::{StridedLayout, StridesN};

#[test]
fn contiguous_iter_yields_memory_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter().copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn row_strided_iter_skips_gaps() {
    let data: Vec<_> = (0..10).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter().copied().collect::<Vec<_>>();
    assert_eq!(values, vec![0, 1, 2, 4, 5, 6]);
}

#[test]
fn reversed_dense_iter_yields_logical_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([6]), StridesN::new([-1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 5) else {
        unreachable!()
    };

    let values = array.iter().copied().collect::<Vec<_>>();
    assert_eq!(values, vec![5, 4, 3, 2, 1, 0]);
}

#[test]
fn zero_stride_iter_preserves_multiplicity() {
    let data: Vec<_> = (0..3).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let mut values = array.iter().copied().collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(values, vec![0, 0, 1, 1, 2, 2]);
}

#[test]
fn construction_rejects_out_of_bounds_positions() {
    let data = [0, 1, 2];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3]), StridesN::new([2])) else {
        unreachable!()
    };
    assert!(ArrayBase::try_compose(data.as_slice(), layout, 0).is_none());
}

#[test]
fn empty_layout_accepts_boundary_origin() {
    let data = [0, 1, 2];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, data.len()) else {
        unreachable!()
    };
    assert_eq!(array.iter().count(), 0);
}

#[test]
fn fold_matches_next_after_partial_consumption() {
    let data: Vec<_> = (0..10).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    let mut iter = array.iter();
    assert_eq!(iter.next().copied(), Some(0));

    let rest = iter.fold(Vec::new(), |mut values, value| {
        values.push(*value);
        values
    });
    assert_eq!(rest, vec![1, 2, 4, 5, 6]);
}

fn bounds(shape: [usize; 2], strides: [isize; 2]) -> (isize, isize) {
    let mut min = 0_isize;
    let mut max = 0_isize;
    for (len, stride) in shape.into_iter().zip(strides) {
        let steps = isize::try_from(len - 1).unwrap_or(isize::MAX);
        let span = steps * stride;
        if stride >= 0 {
            max += span;
        } else {
            min += span;
        }
    }
    (min, max)
}

fn expected_positions(shape: [usize; 2], strides: [isize; 2], origin: usize) -> Vec<usize> {
    let [x_len, y_len] = shape;
    let [x_stride, y_stride] = strides;
    let mut expected = Vec::new();
    for x in 0..x_len {
        for y in 0..y_len {
            let offset = x.cast_signed() * x_stride + y.cast_signed() * y_stride;
            let position = if offset >= 0 {
                origin + usize::try_from(offset).unwrap_or(usize::MAX)
            } else {
                origin - offset.unsigned_abs()
            };
            expected.push(position);
        }
    }
    expected
}

#[hegel::test]
fn iter_preserves_position_multiset(tc: TestCase) {
    let shape: [usize; 2] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(1).max_value(3),
    ));
    let strides: [isize; 2] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let (min, max) = bounds(shape, strides);
    let origin = usize::try_from(-min).unwrap_or(0);
    let data_len = usize::try_from(max - min + 1).unwrap_or(1);
    let data: Vec<_> = (0..data_len).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(data.as_slice(), layout, origin) else {
        unreachable!()
    };

    let mut actual = array.iter().copied().collect::<Vec<_>>();
    let mut expected = expected_positions(shape, strides, origin);
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);

    let mut folded = array.iter().fold(Vec::new(), |mut values, value| {
        values.push(*value);
        values
    });
    folded.sort_unstable();
    assert_eq!(folded, expected);
}
