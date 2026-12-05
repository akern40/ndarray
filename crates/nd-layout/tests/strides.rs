use hegel::{TestCase, generators as gs};
use nd_layout::{Ranked, Strides, StridesN};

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
fn primitive_array_slice_and_ref_implement_strides(tc: TestCase) {
    fn assert_const_rank<const N: usize, S: Strides<NDim = nd_layout::ConstRank<N>>>(_: &S) {}
    fn assert_dyn_rank<S: Strides<NDim = nd_layout::DynRank> + ?Sized>(_: &S) {}

    let raw: [isize; 4] = tc.draw(gs::arrays(gs::integers::<isize>()));
    let strides = StridesN::new(raw);
    let slice: &[isize] = &raw;
    let array_ref: &[isize; 4] = &raw;
    let strides_ref: &StridesN<4> = &strides;

    assert_const_rank::<4, _>(&raw);
    assert_const_rank::<4, _>(&array_ref);
    assert_const_rank::<4, _>(&strides_ref);
    assert_dyn_rank(slice);
    assert_dyn_rank(&slice);

    assert_eq!(raw.ndim(), 4);
    assert_eq!(slice.ndim(), 4);
    assert_eq!(array_ref.ndim(), 4);
    assert_eq!(strides_ref.ndim(), 4);

    for (axis, &expected) in raw.iter().enumerate() {
        assert_eq!(raw.axis_stride(axis), Some(expected));
        assert_eq!(slice.axis_stride(axis), Some(expected));
        assert_eq!(array_ref.axis_stride(axis), Some(expected));
        assert_eq!(strides_ref.axis_stride(axis), Some(expected));
    }
    assert_eq!(raw.axis_stride(4), None);
    assert_eq!(slice.axis_stride(4), None);

    assert_eq!(raw.iter_strides().collect::<Vec<_>>(), raw);
    assert_eq!(slice.iter_strides().collect::<Vec<_>>(), raw);
    assert_eq!(array_ref.iter_strides().collect::<Vec<_>>(), raw);
    assert_eq!(strides_ref.iter_strides().collect::<Vec<_>>(), raw);
}
