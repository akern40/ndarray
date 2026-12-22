#![cfg(feature = "alloc")]

use hegel::{TestCase, generators as gs};
use nd_layout::{
    AxisValuesDyn, DynRank, InsertShapeAxis, Rank, Ranked, RemoveShapeAxis, ReorderShape,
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

#[hegel::test]
fn permute_values_matches_indexed_lookup(tc: TestCase) {
    let values = tc.draw(gs::vecs(gs::integers::<usize>()).max_size(12));
    let n = values.len();
    let order = tc.draw(gs::permutations((0..n).collect::<Vec<_>>()));

    let expected: Vec<usize> = order
        .iter()
        .map(|&idx| *values.get(idx).unwrap_or(&0))
        .collect();
    let mut permuted = AxisValuesDyn::<usize, 4>::new(&values);
    assert_eq!(permuted.permute_values(&order), Some(()));
    assert_eq!(permuted.as_slice(), expected.as_slice());

    let custom_inline: AxisValuesDyn<usize, 2> = AxisValuesDyn::new(&values);
    assert_eq!(custom_inline.as_slice(), values.as_slice());
}

#[test]
fn permute_values_handles_high_rank_above_usize_bits() {
    let n = usize::BITS as usize + 6;
    let values: Vec<usize> = (0..n).collect();
    let order: Vec<usize> = (0..n).map(|i| (i + 7) % n).collect();

    let mut permuted = ShapeDyn::from(values);
    assert_eq!(permuted.permute_values(&order), Some(()));
    assert_eq!(permuted.as_slice(), order.as_slice());
}

#[hegel::test]
fn axis_values_dyn_mutation_iteration_and_conversions(tc: TestCase) {
    let mut reference = tc.draw(gs::vecs(gs::integers::<usize>()).max_size(10));
    let mut dyn_vals: AxisValuesDyn<usize> = reference.iter().copied().collect();

    assert_eq!(dyn_vals.as_slice(), reference.as_slice());

    let extra = tc.draw(gs::integers::<usize>());
    dyn_vals.push(extra);
    reference.push(extra);
    assert_eq!(dyn_vals.as_slice(), reference.as_slice());

    assert_eq!(dyn_vals.pop(), reference.pop());

    let insert_idx = tc.draw(gs::integers::<usize>().max_value(reference.len() + 2));
    if insert_idx <= reference.len() {
        assert_eq!(dyn_vals.try_insert(insert_idx, extra), Some(()));
        reference.insert(insert_idx, extra);
    } else {
        assert_eq!(dyn_vals.try_insert(insert_idx, extra), None);
    }
    assert_eq!(dyn_vals.as_slice(), reference.as_slice());

    let remove_idx = tc.draw(gs::integers::<usize>().max_value(reference.len() + 2));
    let removed = dyn_vals.try_remove(remove_idx);
    if remove_idx < reference.len() {
        assert_eq!(removed, Some(reference.remove(remove_idx)));
    } else {
        assert_eq!(removed, None);
    }
    assert_eq!(dyn_vals.as_slice(), reference.as_slice());

    let via_ref: Vec<usize> = (&dyn_vals).into_iter().copied().collect();
    assert_eq!(via_ref, reference);

    for slot in &mut dyn_vals {
        *slot = slot.wrapping_add(1);
    }
    for slot in &mut reference {
        *slot = slot.wrapping_add(1);
    }
    assert_eq!(dyn_vals.as_slice(), reference.as_slice());

    let via_into: Vec<usize> = dyn_vals.clone().into_iter().collect();
    assert_eq!(via_into, reference);

    let via_rev: Vec<usize> = dyn_vals.clone().into_iter().rev().collect();
    let expected_rev: Vec<usize> = reference.iter().copied().rev().collect();
    assert_eq!(via_rev, expected_rev);

    let other_inline: AxisValuesDyn<usize, 2> = AxisValuesDyn::new(&reference);
    assert_eq!(dyn_vals, other_inline);

    let fixed_res: Result<ShapeN<3>, _> = dyn_vals.clone().try_into();
    if reference.len() == 3 {
        let Ok(fixed) = fixed_res else {
            unreachable!();
        };
        assert_eq!(fixed.as_slice(), reference.as_slice());
    } else {
        assert_eq!(fixed_res, Err(dyn_vals));
    }
}

#[test]
fn axis_values_dyn_constructors_indexing_and_custom_allocator() {
    extern crate alloc;

    use alloc::alloc::Global;
    use core::alloc::{AllocError, Allocator, Layout};
    use core::ptr::NonNull;

    #[derive(Clone, Copy, Default)]
    struct PassthroughAlloc;

    unsafe impl Allocator for PassthroughAlloc {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            Global.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            unsafe { Global.deallocate(ptr, layout) };
        }
    }

    type CustomShape = AxisValuesDyn<usize, 2, PassthroughAlloc>;

    assert_eq!(ShapeDyn::default().ndim(), 0);
    assert_eq!(ShapeDyn::empty().ndim(), 0);
    assert_eq!(ShapeDyn::with_capacity(8).ndim(), 0);
    assert_eq!(ShapeDyn::from_elem(7_usize, 5).as_slice(), &[7; 5]);

    let mut range_test = ShapeDyn::from([10_usize, 20, 30, 40]);
    assert_eq!(range_test.get(1), Some(&20));
    assert_eq!(range_test.get(1..3), Some(&[20, 30][..]));
    assert_eq!(range_test.get(9), None);
    *range_test.get_mut(0).unwrap() = 12;
    assert_eq!(range_test[0], 12);
    assert_eq!(&range_test[1..3], &[20, 30]);
    range_test[1..3].copy_from_slice(&[25, 35]);
    assert_eq!(range_test.as_slice(), &[12, 25, 35, 40]);
    range_test.as_mut()[0] = 15;
    assert_eq!(range_test[0], 15);
    assert_eq!(ShapeDyn::from(&[1_usize, 2, 3]).as_slice(), &[1, 2, 3]);
    assert_eq!(ShapeDyn::from(&vec![4_usize, 5, 6]).as_slice(), &[4, 5, 6]);
    range_test.truncate(2);
    assert_eq!(range_test.as_slice(), &[15, 25]);
    range_test.extend([35, 45]);
    assert_eq!(range_test.as_slice(), &[15, 25, 35, 45]);
    range_test.clear();
    assert_eq!(range_test.ndim(), 0);

    let mut custom: AxisValuesDyn<usize, 2, PassthroughAlloc> =
        AxisValuesDyn::new_in(&[1, 2, 3, 4], PassthroughAlloc);
    assert_eq!(custom, AxisValuesDyn::<usize, 4>::from([1, 2, 3, 4]));
    assert_eq!(custom.as_slice(), &[1, 2, 3, 4]);
    let arr: Result<[usize; 4], _> = custom.clone().try_into();
    assert_eq!(arr, Ok([1, 2, 3, 4]));
    custom.push(5);
    assert_eq!(custom.as_slice(), &[1, 2, 3, 4, 5]);

    let empty_custom = CustomShape::empty_in(PassthroughAlloc);
    assert_eq!(empty_custom.ndim(), 0);
    let filled_custom = CustomShape::from_elem_in(9, 3, PassthroughAlloc);
    assert_eq!(filled_custom.as_slice(), &[9, 9, 9]);
    let from_shape_in_custom =
        CustomShape::from_shape_in(&ShapeN::new([2, 3, 4]), PassthroughAlloc);
    assert_eq!(from_shape_in_custom.as_slice(), &[2, 3, 4]);

    // Default-based constructors on a custom-allocator type alias require no `_in`.
    assert_eq!(CustomShape::default().ndim(), 0);
    assert_eq!(CustomShape::empty().ndim(), 0);
    assert_eq!(CustomShape::with_capacity(4).ndim(), 0);
    assert_eq!(CustomShape::new(&[2, 3, 4]).as_slice(), &[2, 3, 4]);
    assert_eq!(CustomShape::from_elem(8, 3).as_slice(), &[8, 8, 8]);
    assert_eq!(CustomShape::from([1, 2, 3]).as_slice(), &[1, 2, 3]);
    assert_eq!(
        CustomShape::from_shape(&ShapeN::new([4, 5, 6])).as_slice(),
        &[4, 5, 6]
    );
    let collected: CustomShape = [7, 8, 9].into_iter().collect();
    assert_eq!(collected.as_slice(), &[7, 8, 9]);
}
