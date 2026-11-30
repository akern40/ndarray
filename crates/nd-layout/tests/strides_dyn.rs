#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{DynRank, Rank, Ranked, Strides, StridesDyn, StridesN};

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
    let collected: Vec<isize> = stride_values.iter().collect();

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
    assert_eq!(strides.iter().count(), 0);
}
