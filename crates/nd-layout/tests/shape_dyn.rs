#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{DynRank, Rank, Ranked, Shape, ShapeDyn, ShapeN};

#[test]
fn dyn_shape_has_dynamic_rank() {
    fn assert_dynamic<T: Ranked<NDim = DynRank>>(_: &T) {}

    let shape = ShapeDyn::new(&[2, 3, 4]);

    assert_dynamic(&shape);
    assert_eq!(<<ShapeDyn as Ranked>::NDim as Rank>::N, None);
    assert_eq!(<ShapeDyn as Ranked>::NDim::N, None);
    assert_eq!(shape.ndim(), 3);
}

#[hegel::test]
fn dyn_axis_len_matches_backing_slice(tc: TestCase) {
    let lengths = tc.draw(gs::vecs(gs::integers::<usize>()));
    let shape = ShapeDyn::new(&lengths);

    for (axis, expected) in lengths.iter().enumerate() {
        assert_eq!(shape.axis_len(axis), Some(*expected));
    }
    assert_eq!(shape.axis_len(lengths.len()), None);
    assert_eq!(shape.axis_len(usize::MAX), None);
}

#[hegel::test]
fn dyn_iter_yields_axis_lengths_in_order(tc: TestCase) {
    let lengths = tc.draw(gs::vecs(gs::integers::<usize>()));
    let shape = ShapeDyn::new(&lengths);
    let collected: Vec<usize> = shape.iter().collect();

    assert_eq!(collected, lengths);
    assert_eq!(shape.as_slice(), lengths.as_slice());
    assert_eq!(shape.as_ref(), lengths.as_slice());
}

#[hegel::test]
fn dyn_size_matches_checked_product(tc: TestCase) {
    let lengths = tc.draw(gs::vecs(gs::integers::<usize>()));
    let shape = ShapeDyn::new(&lengths);
    let expected = if lengths.contains(&0) {
        Some(0)
    } else {
        lengths
            .iter()
            .try_fold(1_usize, |product, len| product.checked_mul(*len))
    };

    assert_eq!(shape.size(), expected);
}

#[hegel::test]
fn dyn_owning_conversions_round_trip(tc: TestCase) {
    let lengths = tc.draw(gs::vecs(gs::integers::<usize>()));
    let shape = ShapeDyn::new(&lengths);

    assert_eq!(ShapeDyn::from(lengths.as_slice()), shape);
    assert_eq!(ShapeDyn::from(lengths.clone()), shape);
    assert_eq!(ShapeDyn::from(lengths.clone().into_boxed_slice()), shape);
    assert_eq!(
        shape.clone().into_boxed_slice().as_ref(),
        lengths.as_slice()
    );
}

#[test]
fn dyn_fixed_rank_conversions_copy_lengths() {
    let fixed = ShapeN::new([2, 3, 4]);

    assert_eq!(ShapeDyn::from(fixed).as_slice(), &[2, 3, 4]);
    assert_eq!(ShapeDyn::from([2, 3, 4]).as_slice(), &[2, 3, 4]);
}

#[test]
fn dyn_rank_zero_shape_has_one_element() {
    let shape = ShapeDyn::new(&[]);

    assert_eq!(shape.ndim(), 0);
    assert_eq!(shape.axis_len(0), None);
    assert_eq!(shape.size(), Some(1));
    assert_eq!(shape.iter().count(), 0);
}

#[hegel::test]
fn from_shape_and_try_into_fixed_round_trip(tc: TestCase) {
    let lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let fixed = ShapeN::new(lengths);
    let dyn_from_shape = ShapeDyn::from_shape(&fixed);
    let dyn_into = fixed.into_dyn();

    assert_eq!(dyn_from_shape, dyn_into);
    assert_eq!(ShapeDyn::from_shape(&dyn_from_shape), dyn_from_shape);
    assert_eq!(dyn_from_shape.try_into_fixed::<3>(), Some(fixed));
    assert_eq!(ShapeN::<3>::try_from_shape(&dyn_from_shape), Some(fixed));
    assert_eq!(dyn_from_shape.try_into_fixed::<2>(), None);
    assert_eq!(dyn_from_shape.try_into_fixed::<4>(), None);
}
