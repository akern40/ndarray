use hegel::{TestCase, generators as gs};
use nd_layout::{ConstRank, Ranked, Shape, ShapeN};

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
    let collected: Vec<usize> = shape.iter().collect();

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
    assert_eq!(shape.iter().count(), 0);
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

    fn iter(&self) -> Self::Iter<'_> {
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
