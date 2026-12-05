use hegel::{TestCase, generators as gs};
use nd_layout::{Order, Ranked, ShapeN};
use nd_strided::{Strides, StridesN};

#[hegel::test]
fn axis_stride_matches_backing_array(tc: TestCase) {
    let strides: [isize; 4] = tc.draw(gs::arrays(gs::integers::<isize>()));
    let stride_values = StridesN::new(strides);

    for (axis, expected) in strides.iter().enumerate() {
        assert_eq!(stride_values.axis_stride(axis), Some(*expected));
    }
    assert_eq!(stride_values.axis_stride(4), None);
    assert_eq!(stride_values.axis_stride(usize::MAX), None);
}

#[hegel::test]
fn iter_yields_axis_strides_in_order(tc: TestCase) {
    let strides: [isize; 4] = tc.draw(gs::arrays(gs::integers::<isize>()));
    let stride_values = StridesN::new(strides);
    let collected: Vec<isize> = stride_values.iter_strides().collect();

    assert_eq!(collected.as_slice(), &strides[..]);
}

#[hegel::test]
fn array_conversions_round_trip(tc: TestCase) {
    let strides: [isize; 4] = tc.draw(gs::arrays(gs::integers::<isize>()));
    let stride_values = StridesN::new(strides);
    let from_array = StridesN::<4>::from(strides);
    let back_into_array: [isize; 4] = stride_values.into();

    assert_eq!(stride_values, from_array);
    assert_eq!(back_into_array, strides);
    assert_eq!(stride_values.as_array(), &strides);
    assert_eq!(stride_values.as_slice(), &strides[..]);
    assert_eq!(stride_values.as_ref(), &strides[..]);
}

#[test]
fn rank_zero_strides_have_no_axes() {
    let strides = StridesN::<0>::new([]);

    assert_eq!(strides.ndim(), 0);
    assert_eq!(strides.axis_stride(0), None);
    assert_eq!(strides.iter_strides().count(), 0);
}

#[hegel::test]
fn strides_ref_implements_strides(tc: TestCase) {
    fn assert_const_rank<const N: usize, S: Strides<NDim = nd_layout::ConstRank<N>>>(_: &S) {}

    let raw: [isize; 4] = tc.draw(gs::arrays(gs::integers::<isize>()));
    let strides = StridesN::new(raw);
    let strides_ref: &StridesN<4> = &strides;

    assert_const_rank::<4, _>(&strides);
    assert_const_rank::<4, _>(&strides_ref);

    assert_eq!(strides_ref.ndim(), 4);

    for (axis, &expected) in raw.iter().enumerate() {
        assert_eq!(strides_ref.axis_stride(axis), Some(expected));
    }
    assert_eq!(strides_ref.axis_stride(4), None);
    assert_eq!(strides_ref.iter_strides().collect::<Vec<_>>(), raw);
}

#[hegel::test]
fn contiguous_strides_match_axis_products_and_reversal(tc: TestCase) {
    let lens: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(16)));
    let shape = ShapeN::new(lens);
    let rev_shape = ShapeN::new([lens[3], lens[2], lens[1], lens[0]]);

    let Some(row) = StridesN::row_major(&shape) else {
        unreachable!()
    };
    let Some(col) = StridesN::col_major(&shape) else {
        unreachable!()
    };
    assert_eq!(StridesN::contiguous(&shape, Order::RowMajor), Some(row));
    assert_eq!(StridesN::contiguous(&shape, Order::ColMajor), Some(col));

    let Some(rev_row) = StridesN::row_major(&rev_shape) else {
        unreachable!()
    };
    assert_eq!(
        col.as_array(),
        &[
            rev_row.as_array()[3],
            rev_row.as_array()[2],
            rev_row.as_array()[1],
            rev_row.as_array()[0],
        ]
    );

    assert_eq!(row.as_array()[3], 1);
    assert_eq!(col.as_array()[0], 1);
}

#[test]
fn contiguous_strides_edge_cases_and_overflow() {
    assert_eq!(
        StridesN::row_major(&ShapeN::new([])),
        Some(StridesN::new([]))
    );
    assert_eq!(
        StridesN::col_major(&ShapeN::new([])),
        Some(StridesN::new([]))
    );
    assert_eq!(
        StridesN::row_major(&ShapeN::new([usize::MAX])),
        Some(StridesN::new([1]))
    );
    assert_eq!(
        StridesN::col_major(&ShapeN::new([usize::MAX])),
        Some(StridesN::new([1]))
    );
    assert_eq!(
        StridesN::row_major(&ShapeN::new([2, 3, 4])),
        Some(StridesN::new([12, 4, 1]))
    );
    assert_eq!(
        StridesN::col_major(&ShapeN::new([2, 3, 4])),
        Some(StridesN::new([1, 2, 6]))
    );
    assert_eq!(
        StridesN::row_major(&ShapeN::new([0, 3])),
        Some(StridesN::new([3, 1]))
    );
    assert_eq!(
        StridesN::row_major(&ShapeN::new([3, 0])),
        Some(StridesN::new([0, 1]))
    );
    assert_eq!(
        StridesN::col_major(&ShapeN::new([0, 3])),
        Some(StridesN::new([1, 0]))
    );
    assert_eq!(
        StridesN::col_major(&ShapeN::new([3, 0])),
        Some(StridesN::new([1, 3]))
    );
    assert_eq!(StridesN::row_major(&ShapeN::new([2, usize::MAX])), None);
    assert_eq!(StridesN::col_major(&ShapeN::new([usize::MAX, 2])), None);
}
