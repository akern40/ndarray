use hegel::{TestCase, generators as gs};
use nd_layout::{
    CoBroadcast, CoBroadcastTo, ConstRank, InsertShapeAxis, Ranked, RemoveShapeAxis, ReorderShape,
    ResizeAxis, SelectAxis, Shape, ShapeN, TryFromAxisLens,
};

#[test]
fn shape_constructor_uses_exact_rank() {
    assert_eq!(
        ShapeN::<4>::try_from_fn(4, |axis| Some(axis + 2)),
        Some(ShapeN::new([2, 3, 4, 5]))
    );
    assert_eq!(ShapeN::<2>::try_from_fn(3, |_| unreachable!()), None);
    assert_eq!(
        ShapeN::<0>::try_from_fn(0, |_| unreachable!()),
        Some(ShapeN::new([]))
    );
    assert_eq!(
        ShapeN::<4>::try_from_fn(4, |axis| match axis {
            0 => Some(2),
            1 => None,
            _ => unreachable!(),
        }),
        None
    );
}

#[hegel::test]
fn shape_constructor_round_trips_only_at_matching_rank(tc: TestCase) {
    let shape = ShapeN::<4>::new(tc.draw(gs::arrays(gs::integers::<usize>())));
    let ndim = tc.draw(gs::integers::<usize>().max_value(8));
    assert_eq!(
        ShapeN::try_from_fn(shape.ndim(), |i| shape.axis_len(i)),
        Some(shape)
    );
    assert_eq!(
        ShapeN::try_from_fn(ndim, |i| {
            assert_eq!(ndim, shape.ndim());
            shape.axis_len(i)
        }),
        (ndim == shape.ndim()).then_some(shape)
    );
}

#[hegel::test]
fn axis_len_matches_backing_array(tc: TestCase) {
    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let shape = ShapeN::new(lengths);

    for (axis, expected) in lengths.iter().enumerate() {
        assert_eq!(shape.axis_len(axis), Some(*expected));
    }
    assert_eq!(shape.axis_len(4), None);
    assert_eq!(shape.axis_len(usize::MAX), None);
}

#[hegel::test]
fn iter_yields_axis_lengths_in_order(tc: TestCase) {
    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let shape = ShapeN::new(lengths);
    let collected: Vec<usize> = shape.iter_lens().collect();

    assert_eq!(collected.as_slice(), &lengths[..]);
}

#[hegel::test]
fn size_matches_checked_product(tc: TestCase) {
    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let shape = ShapeN::new(lengths);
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
fn array_conversions_round_trip(tc: TestCase) {
    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let shape = ShapeN::new(lengths);
    let from_array = ShapeN::<4>::from(lengths);
    let back_into_array: [usize; 4] = shape.into();

    assert_eq!(shape, from_array);
    assert_eq!(back_into_array, lengths);
    assert_eq!(shape.as_array(), &lengths);
    assert_eq!(shape.as_slice(), &lengths[..]);
}

#[test]
fn rank_zero_shape_has_one_element() {
    let shape = ShapeN::<0>::new([]);

    assert_eq!(shape.ndim(), 0);
    assert_eq!(shape.axis_len(0), None);
    assert_eq!(shape.size(), Some(1));
    assert_eq!(shape.iter_lens().count(), 0);
}

#[test]
fn size_is_none_when_product_overflows() {
    let shape = ShapeN::new([2, usize::MAX]);

    assert_eq!(shape.size(), None);
}

#[test]
fn zero_length_axis_makes_size_zero_regardless_of_order() {
    let shape = ShapeN::new([2, usize::MAX, 0]);

    assert_eq!(shape.size(), Some(0));
}

#[derive(Debug, Eq, PartialEq)]
struct CustomShape<const N: usize>([usize; N]);

impl<const N: usize> Ranked for CustomShape<N> {
    type NDim = ConstRank<N>;

    fn ndim(&self) -> usize {
        N
    }
}

impl<const N: usize> Shape for CustomShape<N> {
    type Iter<'a>
        = core::iter::Copied<core::slice::Iter<'a, usize>>
    where
        Self: 'a;

    fn axis_len(&self, axis: usize) -> Option<usize> {
        self.0.get(axis).copied()
    }

    fn iter_lens(&self) -> Self::Iter<'_> {
        self.0.iter().copied()
    }
}

#[hegel::test]
fn try_from_shape_converts_matching_rank_and_rejects_mismatch(tc: TestCase) {
    let lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let custom = CustomShape(lengths);
    let fixed = ShapeN::new(lengths);

    assert_eq!(ShapeN::<3>::try_from_shape(&custom), Some(fixed));
    assert_eq!(ShapeN::<3>::try_from_shape(&fixed), Some(fixed));
    assert_eq!(ShapeN::<2>::try_from_shape(&custom), None);
    assert_eq!(ShapeN::<4>::try_from_shape(&custom), None);
    assert_eq!(
        ShapeN::<0>::try_from_shape(&CustomShape([])),
        Some(ShapeN::new([]))
    );
}

#[hegel::test]
fn resize_and_reorder_shape_preserve_rank_and_values(tc: TestCase) {
    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let axis = tc.draw(gs::integers::<usize>().max_value(3));
    let other_axis = tc.draw(gs::integers::<usize>().max_value(3));
    let new_len = tc.draw(gs::integers::<usize>());
    let shape = ShapeN::new(lengths);

    let Some(resized) = shape.resize_axis(axis, new_len) else {
        unreachable!()
    };
    assert_eq!(
        shape.axis(axis).and_then(|sel| sel.resize(new_len)),
        Some(resized)
    );
    for (i, &len) in lengths.iter().enumerate() {
        let expected = if i == axis { new_len } else { len };
        assert_eq!(resized.axis_len(i), Some(expected));
    }
    assert_eq!(shape.resize_axis(4, new_len), None);

    let reversed = shape.reverse_axes();
    assert_eq!(reversed.reverse_axes(), shape);
    for i in 0..4 {
        assert_eq!(reversed.axis_len(i), Some(lengths[3 - i]));
    }

    let Some(swapped) = shape.swap_axes(axis, other_axis) else {
        unreachable!()
    };
    assert_eq!(swapped.swap_axes(axis, other_axis), Some(shape));
    assert_eq!(shape.swap_axes(0, 4), None);

    let order = [2, 0, 3, 1];
    let Some(permuted) = shape.permute_axes(&order) else {
        unreachable!()
    };
    assert_eq!(
        permuted.as_array(),
        &[lengths[2], lengths[0], lengths[3], lengths[1]]
    );
    assert_eq!(shape.permute_axes(&[0, 1, 1, 2]), None);
    assert_eq!(shape.permute_axes(&[0, 1, 2]), None);
}

#[hegel::test]
fn insert_and_remove_shape_axis_round_trip(tc: TestCase) {
    let lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>()));
    let axis = tc.draw(gs::integers::<usize>().max_value(3));
    let inserted_len = tc.draw(gs::integers::<usize>());
    let shape = ShapeN::new(lengths);

    let Some(inserted) = shape.insert_axis(axis, inserted_len) else {
        unreachable!()
    };
    assert_eq!(inserted.axis_len(axis), Some(inserted_len));
    assert_eq!(inserted.remove_axis(axis), Some(shape));
    assert_eq!(
        inserted
            .axis(axis)
            .and_then(nd_layout::AxisSelection::remove),
        Some(shape)
    );
    assert_eq!(shape.insert_axis(4, inserted_len), None);
    assert_eq!(inserted.remove_axis(4), None);
}

#[hegel::test]
fn co_broadcast_is_commutative_and_matches_rules(tc: TestCase) {
    let a: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let b: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(4)));
    let lhs = ShapeN::new(a);
    let rhs = ShapeN::new(b);

    let mut expected = [0; 4];
    let mut compatible = true;
    for i in 0..4 {
        if a[i] == b[i] {
            expected[i] = a[i];
        } else if a[i] == 1 {
            expected[i] = b[i];
        } else if b[i] == 1 {
            expected[i] = a[i];
        } else {
            compatible = false;
            break;
        }
    }

    let result = lhs.co_broadcast(&rhs);
    assert_eq!(result, rhs.co_broadcast(&lhs));
    assert_eq!(lhs.co_broadcast(&lhs), Some(lhs));
    assert_eq!(lhs.co_broadcast_to::<ShapeN<4>>(&rhs), result);
    assert_eq!(lhs.co_broadcast_to::<ShapeN<3>>(&rhs), None);
    assert_eq!(
        lhs.co_broadcast_to::<ShapeN<5>>(&rhs),
        result.and_then(|s| s.insert_axis(0, 1)),
    );
    if compatible {
        assert_eq!(result, Some(ShapeN::new(expected)));
    } else {
        assert_eq!(result, None);
    }
}

#[test]
fn shape_rank_0_and_rank_12_ceiling() {
    let r0 = ShapeN::<0>::new([]);
    let Some(r1) = r0.insert_axis(0, 7) else {
        unreachable!()
    };
    assert_eq!(r1, ShapeN::new([7]));
    assert_eq!(r1.remove_axis(0), Some(r0));

    let r11 = ShapeN::new([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    let Some(r12) = r11.insert_axis(11, 12) else {
        unreachable!()
    };
    assert_eq!(r12.as_array(), &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    assert_eq!(r12.remove_axis(11), Some(r11));
}

#[hegel::test]
fn shape_ref_implements_shape(tc: TestCase) {
    fn assert_const_rank<const N: usize, S: Shape<NDim = ConstRank<N>>>(_: &S) {}

    let lengths: [usize; 4] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(8)));
    let shape = ShapeN::new(lengths);
    let shape_ref: &ShapeN<4> = &shape;

    assert_const_rank::<4, _>(&shape);
    assert_const_rank::<4, _>(&shape_ref);

    assert_eq!(shape_ref.ndim(), 4);
    assert_eq!(shape_ref.size(), shape.size());

    for (axis, &expected) in lengths.iter().enumerate() {
        assert_eq!(shape_ref.axis_len(axis), Some(expected));
    }
    assert_eq!(shape_ref.axis_len(4), None);
    assert_eq!(shape_ref.iter_lens().collect::<Vec<_>>(), lengths);

    assert_eq!(ShapeN::<4>::try_from_shape(&shape_ref), Some(shape));
    assert_eq!(ShapeN::<3>::try_from_shape(&shape_ref), None);
}
