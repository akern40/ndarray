#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{DynRank, Order, Rank, Ranked, ShapeDyn};
use nd_strided::{Strides, StridesDyn, StridesN};

#[test]
fn dyn_strides_have_dynamic_rank() {
    fn assert_dynamic<T: Ranked<NDim = DynRank>>(_: &T) {}

    let strides = StridesDyn::new(&[4, -1, 0]);

    assert_dynamic(&strides);
    assert_eq!(<<StridesDyn as Ranked>::NDim as Rank>::N, None);
    assert_eq!(<StridesDyn as Ranked>::NDim::N, None);
    assert_eq!(strides.ndim(), 3);
}

#[hegel::test]
fn dyn_axis_stride_matches_backing_slice(tc: TestCase) {
    let strides = tc.draw(gs::vecs(gs::integers::<isize>()));
    let stride_values = StridesDyn::new(&strides);

    for (axis, expected) in strides.iter().enumerate() {
        assert_eq!(stride_values.axis_stride(axis), Some(*expected));
    }
    assert_eq!(stride_values.axis_stride(strides.len()), None);
    assert_eq!(stride_values.axis_stride(usize::MAX), None);
}

#[hegel::test]
fn dyn_iter_yields_axis_strides_in_order(tc: TestCase) {
    let strides = tc.draw(gs::vecs(gs::integers::<isize>()));
    let stride_values = StridesDyn::new(&strides);
    let collected: Vec<isize> = stride_values.iter_strides().collect();

    assert_eq!(collected, strides);
    assert_eq!(stride_values.as_slice(), strides.as_slice());
    assert_eq!(stride_values.as_ref(), strides.as_slice());
}

#[hegel::test]
fn dyn_owning_conversions_round_trip(tc: TestCase) {
    let strides = tc.draw(gs::vecs(gs::integers::<isize>()));
    let stride_values = StridesDyn::new(&strides);

    assert_eq!(StridesDyn::from(strides.as_slice()), stride_values);
    assert_eq!(StridesDyn::from(strides.clone()), stride_values);
    assert_eq!(
        StridesDyn::from(strides.clone().into_boxed_slice()),
        stride_values
    );
    assert_eq!(
        stride_values.clone().into_boxed_slice().as_ref(),
        strides.as_slice()
    );
}

#[test]
fn dyn_fixed_rank_conversions_copy_strides() {
    let fixed = StridesN::new([4, -1, 0]);

    assert_eq!(StridesDyn::from(fixed).as_slice(), &[4, -1, 0]);
    assert_eq!(StridesDyn::from([4, -1, 0]).as_slice(), &[4, -1, 0]);
}

#[test]
fn dyn_rank_zero_strides_have_no_axes() {
    let strides = StridesDyn::new(&[]);

    assert_eq!(strides.ndim(), 0);
    assert_eq!(strides.axis_stride(0), None);
    assert_eq!(strides.iter_strides().count(), 0);
}

#[hegel::test]
fn vec_and_boxed_slice_implement_dyn_strides(tc: TestCase) {
    fn assert_dyn_rank<S: Strides<NDim = DynRank>>(_: &S) {}

    let vec_strides = tc.draw(gs::vecs(gs::integers::<isize>()));
    let boxed: Box<[isize]> = vec_strides.clone().into_boxed_slice();
    let dyn_strides = StridesDyn::new(&vec_strides);
    let vec_ref: &Vec<isize> = &vec_strides;
    let dyn_ref: &StridesDyn = &dyn_strides;

    assert_dyn_rank(&vec_strides);
    assert_dyn_rank(&boxed);
    assert_dyn_rank(&vec_ref);
    assert_dyn_rank(&dyn_ref);

    assert_eq!(vec_strides.ndim(), vec_strides.len());
    assert_eq!(boxed.ndim(), vec_strides.len());

    for (axis, &expected) in vec_strides.iter().enumerate() {
        assert_eq!(vec_strides.axis_stride(axis), Some(expected));
        assert_eq!(boxed.axis_stride(axis), Some(expected));
        assert_eq!(vec_ref.axis_stride(axis), Some(expected));
        assert_eq!(dyn_ref.axis_stride(axis), Some(expected));
    }
    assert_eq!(vec_strides.axis_stride(vec_strides.len()), None);
    assert_eq!(boxed.axis_stride(vec_strides.len()), None);

    assert_eq!(vec_strides.iter_strides().collect::<Vec<_>>(), vec_strides);
    assert_eq!(boxed.iter_strides().collect::<Vec<_>>(), vec_strides);
}

#[hegel::test]
fn dyn_contiguous_strides_match_fixed_rank(tc: TestCase) {
    let lens: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(16)));
    let dyn_shape = ShapeDyn::new(&lens);

    let Some(fixed_row) = StridesN::row_major(&lens) else {
        unreachable!()
    };
    let Some(fixed_col) = StridesN::col_major(&lens) else {
        unreachable!()
    };

    assert_eq!(
        StridesDyn::row_major(&lens),
        Some(StridesDyn::from(fixed_row))
    );
    assert_eq!(
        StridesDyn::row_major(lens.as_slice()),
        Some(StridesDyn::from(fixed_row))
    );
    assert_eq!(
        StridesDyn::row_major(&dyn_shape),
        Some(StridesDyn::from(fixed_row))
    );
    assert_eq!(
        StridesDyn::col_major(&dyn_shape),
        Some(StridesDyn::from(fixed_col))
    );
    assert_eq!(
        StridesDyn::contiguous(&dyn_shape, Order::ColMajor),
        Some(StridesDyn::from(fixed_col))
    );
}
