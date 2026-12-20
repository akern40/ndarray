#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{
    CoBroadcast, CoBroadcastTo, DynRank, InsertShapeAxis, Rank, Ranked, RemoveShapeAxis,
    ReorderShape, ResizeAxis, SelectAxis, Shape, ShapeDyn, ShapeN, TryFromAxisLens,
};

#[test]
fn dynamic_shape_constructor_uses_exact_rank() {
    assert_eq!(
        ShapeDyn::try_from_fn(2, |axis| Some(axis + 2)),
        Some(ShapeDyn::new(&[2, 3]))
    );
    assert_eq!(
        ShapeDyn::try_from_fn(0, |_| unreachable!()),
        Some(ShapeDyn::new(&[]))
    );
    assert_eq!(
        ShapeDyn::try_from_fn(2, |axis| {
            assert_eq!(axis, 0);
            None
        }),
        None
    );
}

#[hegel::test]
fn dynamic_shape_constructor_round_trips(tc: TestCase) {
    let ndim = tc.draw(gs::integers::<usize>().max_value(12));
    let lens: Vec<_> = (0..ndim)
        .map(|_| tc.draw(gs::integers::<usize>()))
        .collect();
    let shape = ShapeDyn::from(lens);
    assert_eq!(
        ShapeDyn::try_from_fn(shape.ndim(), |i| shape.axis_len(i)),
        Some(shape)
    );
}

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
fn co_broadcast_agrees_across_mixed_ranks(tc: TestCase) {
    let a: [usize; 2] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let b: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let fixed_a = ShapeN::new(a);
    let fixed_b = ShapeN::new(b);
    let dyn_a = fixed_a.into_dyn();
    let dyn_b = fixed_b.into_dyn();

    let res_dd = dyn_a.co_broadcast(&dyn_b);
    let res_fd = fixed_a.co_broadcast(&dyn_b);
    let res_df = dyn_a.co_broadcast(&fixed_b);
    let res_rev = dyn_b.co_broadcast(&dyn_a);

    assert_eq!(res_dd, res_fd);
    assert_eq!(res_dd, res_df);
    assert_eq!(res_dd, res_rev);
    assert_eq!(res_dd, fixed_a.co_broadcast_to::<ShapeDyn>(&fixed_b));
    assert_eq!(dyn_a.co_broadcast(&ShapeN::new([])), Some(dyn_a.clone()));
    assert_eq!(
        fixed_a.co_broadcast_to::<ShapeN<2>>(&ShapeN::new([])),
        Some(fixed_a)
    );

    let padded_a = ShapeN::new([1, 1, a[0], a[1]]);
    assert_eq!(
        res_dd.as_ref().and_then(ShapeDyn::try_into_fixed::<4>),
        padded_a.co_broadcast(&fixed_b)
    );
    assert_eq!(
        res_dd.as_ref().and_then(ShapeDyn::try_into_fixed::<4>),
        fixed_a.co_broadcast_to::<ShapeN<4>>(&fixed_b)
    );
}

fn derived_shape(tc: &TestCase, target: &[usize]) -> ShapeDyn {
    let drop = tc.draw(gs::integers::<usize>().max_value(target.len()));
    ShapeDyn::from(
        target
            .iter()
            .skip(drop)
            .map(|&len| if tc.draw(gs::booleans()) { len } else { 1 })
            .collect::<Vec<_>>(),
    )
}

#[hegel::test]
fn co_broadcast_of_compatible_shapes_is_associative_and_bounded(tc: TestCase) {
    let target: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(5)));
    let a = derived_shape(&tc, &target);
    let b = derived_shape(&tc, &target);
    let c = derived_shape(&tc, &target);
    let target = ShapeDyn::new(&target);
    let Some(ab) = a.co_broadcast(&b) else {
        unreachable!()
    };
    let Some(bc) = b.co_broadcast(&c) else {
        unreachable!()
    };
    let abc = ab.co_broadcast(&c);
    assert!(abc.is_some());
    assert_eq!(abc, a.co_broadcast(&bc));
    assert_eq!(a.co_broadcast(&ab), Some(ab.clone()));
    assert_eq!(b.co_broadcast(&ab), Some(ab.clone()));
    assert_eq!(ab.co_broadcast(&target), Some(target));
}

#[hegel::test]
fn co_broadcast_rejects_a_single_incompatible_aligned_axis(tc: TestCase) {
    let mut target: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(5)));
    let axis_from_right = tc.draw(gs::integers::<usize>().max_value(2));
    let len = target.iter_mut().rev().nth(axis_from_right).unwrap();
    *len = (*len).max(2);
    let a = target
        .iter()
        .skip(usize::from(tc.draw(gs::booleans())))
        .copied()
        .collect::<Vec<_>>();
    let mut b = target
        .iter()
        .skip(usize::from(tc.draw(gs::booleans())))
        .copied()
        .collect::<Vec<_>>();
    *b.iter_mut().rev().nth(axis_from_right).unwrap() += 1;
    assert_eq!(ShapeDyn::from(a).co_broadcast(&ShapeDyn::from(b)), None);
}

#[hegel::test]
fn dyn_shape_ref_implements_dyn_shape(tc: TestCase) {
    fn assert_dyn_rank<S: Shape<NDim = DynRank>>(_: &S) {}

    let vec_shape = tc.draw(gs::vecs(gs::integers::<usize>().max_value(8)));
    let dyn_shape = ShapeDyn::new(&vec_shape);
    let dyn_ref: &ShapeDyn = &dyn_shape;

    assert_dyn_rank(&dyn_shape);
    assert_dyn_rank(&dyn_ref);

    assert_eq!(dyn_ref.ndim(), vec_shape.len());
    assert_eq!(dyn_ref.size(), dyn_shape.size());

    for (axis, &expected) in vec_shape.iter().enumerate() {
        assert_eq!(dyn_ref.axis_len(axis), Some(expected));
    }
    assert_eq!(dyn_ref.axis_len(vec_shape.len()), None);
    assert_eq!(dyn_ref.iter_lens().collect::<Vec<_>>(), vec_shape);
    assert_eq!(ShapeDyn::from_shape(&dyn_ref), dyn_shape);
}
