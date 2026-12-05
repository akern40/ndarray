use hegel::{TestCase, generators as gs};
#[cfg(feature = "alloc")]
use nd_layout::ShapeDyn;
use nd_layout::{IndexSpace, Ranked, ShapeN};

fn small_lengths(tc: &TestCase) -> [usize; 3] {
    tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)))
}

#[hegel::test]
fn contains_matches_pointwise_bounds(tc: TestCase) {
    let lengths = small_lengths(&tc);
    let index: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(5)));
    let shape = ShapeN::new(lengths);
    let expected = index
        .iter()
        .zip(lengths.iter())
        .all(|(position, len)| *position < *len);

    assert_eq!(shape.contains(&index), expected);

    #[cfg(feature = "alloc")]
    {
        let dyn_shape = ShapeDyn::new(&lengths);
        assert_eq!(dyn_shape.contains(&index), expected);
        assert!(!dyn_shape.contains(&[0, 0]));
        assert!(!dyn_shape.contains(&[0, 0, 0, 0]));
    }
}

#[test]
fn rank_zero_shape_contains_empty_index() {
    let shape = ShapeN::<0>::new([]);
    assert!(shape.contains(&[]));
}

#[test]
fn index_space_exposes_rank_matching_shape() {
    fn space_ndim<I: IndexSpace>(space: &I) -> usize {
        assert_eq!(space.ndim(), space.shape().ndim());
        space.ndim()
    }

    let shape = ShapeN::new([2, 3, 4]);
    assert_eq!(space_ndim(&shape), 3);
}
