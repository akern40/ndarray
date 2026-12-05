#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{
    BroadcastShape, DynRank, InsertShapeAxis, Rank, Ranked, RemoveShapeAxis, ReorderShape,
    ResizeAxis, SelectAxis, Shape, ShapeDyn, ShapeN,
};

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
    let collected: Vec<usize> = shape.iter_lens().collect();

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
    assert_eq!(shape.iter_lens().count(), 0);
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

#[hegel::test]
fn dyn_shape_ops_match_fixed_rank(tc: TestCase) {
    let lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(5)));
    let axis = tc.draw(gs::integers::<usize>().max_value(2));
    let insert_axis = tc.draw(gs::integers::<usize>().max_value(3));
    let new_len = tc.draw(gs::integers::<usize>().max_value(5));

    let fixed = ShapeN::new(lengths);
    let dyn_shape = fixed.into_dyn();

    assert_eq!(
        dyn_shape
            .clone()
            .resize_axis(axis, new_len)
            .and_then(|s| s.try_into_fixed::<3>()),
        fixed.resize_axis(axis, new_len)
    );
    assert_eq!(
        dyn_shape
            .clone()
            .axis(axis)
            .and_then(|sel| sel.resize(new_len))
            .and_then(|s| s.try_into_fixed::<3>()),
        fixed.resize_axis(axis, new_len)
    );
    assert_eq!(
        dyn_shape.clone().reverse_axes().try_into_fixed::<3>(),
        Some(fixed.reverse_axes())
    );
    assert_eq!(
        dyn_shape
            .clone()
            .swap_axes(0, axis)
            .and_then(|s| s.try_into_fixed::<3>()),
        fixed.swap_axes(0, axis)
    );
    assert_eq!(
        dyn_shape
            .clone()
            .permute_axes(&[2, 0, 1])
            .and_then(|s| s.try_into_fixed::<3>()),
        fixed.permute_axes(&[2, 0, 1])
    );
    assert_eq!(
        dyn_shape
            .clone()
            .remove_axis(axis)
            .and_then(|s| s.try_into_fixed::<2>()),
        fixed.remove_axis(axis)
    );
    assert_eq!(
        dyn_shape
            .insert_axis(insert_axis, new_len)
            .and_then(|s| s.try_into_fixed::<4>()),
        fixed.insert_axis(insert_axis, new_len)
    );
}

#[hegel::test]
fn dyn_broadcast_shape_right_aligns_mixed_ranks(tc: TestCase) {
    let a: [usize; 2] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let b: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let fixed_a = ShapeN::new(a);
    let fixed_b = ShapeN::new(b);
    let dyn_a = fixed_a.into_dyn();
    let dyn_b = fixed_b.into_dyn();

    let res_dd = dyn_a.broadcast_with(&dyn_b);
    let res_fd = fixed_a.broadcast_with(&dyn_b);
    let res_df = dyn_a.broadcast_with(&fixed_b);
    let res_rev = dyn_b.broadcast_with(&dyn_a);

    assert_eq!(res_dd, res_fd);
    assert_eq!(res_dd, res_df);
    assert_eq!(res_dd, res_rev);

    let padded_a = ShapeN::new([1, 1, a[0], a[1]]);
    assert_eq!(
        res_dd.and_then(|s| s.try_into_fixed::<4>()),
        padded_a.broadcast_with(&fixed_b)
    );
}

#[hegel::test]
fn vec_and_boxed_slice_implement_dyn_shape(tc: TestCase) {
    fn assert_dyn_rank<S: Shape<NDim = DynRank>>(_: &S) {}

    let vec_shape = tc.draw(gs::vecs(gs::integers::<usize>().max_value(8)));
    let boxed: Box<[usize]> = vec_shape.clone().into_boxed_slice();
    let dyn_shape = ShapeDyn::new(&vec_shape);
    let vec_ref: &Vec<usize> = &vec_shape;
    let dyn_ref: &ShapeDyn = &dyn_shape;

    assert_dyn_rank(&vec_shape);
    assert_dyn_rank(&boxed);
    assert_dyn_rank(&vec_ref);
    assert_dyn_rank(&dyn_ref);

    assert_eq!(vec_shape.ndim(), vec_shape.len());
    assert_eq!(boxed.ndim(), vec_shape.len());
    assert_eq!(vec_shape.size(), dyn_shape.size());
    assert_eq!(boxed.size(), dyn_shape.size());

    for (axis, &expected) in vec_shape.iter().enumerate() {
        assert_eq!(vec_shape.axis_len(axis), Some(expected));
        assert_eq!(boxed.axis_len(axis), Some(expected));
        assert_eq!(vec_ref.axis_len(axis), Some(expected));
        assert_eq!(dyn_ref.axis_len(axis), Some(expected));
    }
    assert_eq!(vec_shape.axis_len(vec_shape.len()), None);
    assert_eq!(boxed.axis_len(vec_shape.len()), None);

    assert_eq!(vec_shape.iter_lens().collect::<Vec<_>>(), vec_shape);
    assert_eq!(boxed.iter_lens().collect::<Vec<_>>(), vec_shape);
    assert_eq!(ShapeDyn::from_shape(&vec_shape), dyn_shape);
    assert_eq!(ShapeDyn::from_shape(&boxed), dyn_shape);
    assert_eq!(ShapeDyn::from_shape(vec_shape.as_slice()), dyn_shape);
}
