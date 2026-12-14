use hegel::{TestCase, generators as gs};
use nd_core::{Array, ArrayRef, ArrayView};
use nd_cow::CowArray;
use nd_layout::{Order, ShapeDyn, ShapeN};
use nd_owned::OwnedBuf;
use nd_storage::PtrCursor;
use nd_strided::{StridedLayout, StridedLayoutN, StridesDyn, StridesN};

fn sum_erased(arr: &ArrayRef<PtrCursor<i32>, StridedLayoutN<2>>) -> i32 {
    arr.iter_ord(Order::RowMajor).fold(0, |acc, &x| acc + x)
}

#[test]
fn cow_array_borrows_until_mutated_and_materializes_contiguous() {
    let data = [10_i32, 20, 30, 40, 50, 60];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([-3, -1])) else {
        unreachable!();
    };
    let Some(view) = ArrayView::try_from_slice(&data, layout, 5) else {
        unreachable!();
    };
    let mut cow: CowArray<'_, OwnedBuf<i32>, StridedLayoutN<2>> = CowArray::from_view(view);

    assert!(cow.is_borrowed());
    assert!(!cow.is_owned());
    assert_eq!(sum_erased(&cow), 210);
    assert_eq!(cow.get(&[0, 0]), Some(&60));

    let borrowed_clone = cow.clone();
    assert!(borrowed_clone.is_borrowed());

    if let Some(slot) = cow.get_mut(&[0, 0]) {
        *slot = 100;
    }

    assert!(cow.is_owned());
    assert_eq!(cow.get(&[0, 0]), Some(&100));
    assert_eq!(
        cow.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![100, 50, 40, 30, 20, 10]
    );
    assert_eq!(data, [10, 20, 30, 40, 50, 60]);
    assert_eq!(borrowed_clone.get(&[0, 0]), Some(&60));

    let owned = cow.into_owned();
    assert_eq!(sum_erased(&owned), 250);
}

#[test]
fn cow_array_from_owned_mutates_in_place_and_supports_dyn_layout() {
    let Some(layout) = StridedLayout::try_new(ShapeDyn::new(&[2, 2]), StridesDyn::new(&[2, 1]))
    else {
        unreachable!();
    };
    let Some(owned) = Array::try_new(OwnedBuf::from(vec![1_i32, 2, 3, 4]), layout, 0) else {
        unreachable!();
    };
    let mut cow = CowArray::from_owned(owned);
    assert!(cow.is_owned());

    if let Some(slot) = cow.get_mut(&[1, 1]) {
        *slot = 40;
    }
    assert_eq!(
        cow.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![1, 2, 3, 40]
    );

    let cloned = cow.clone();
    assert!(cloned.is_owned());
    assert_eq!(
        cloned.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![1, 2, 3, 40]
    );

    let back = cow.into_owned();
    assert_eq!(
        back.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![1, 2, 3, 40]
    );
}

#[hegel::test]
fn cow_array_preserves_borrowed_source_on_write(tc: TestCase) {
    let values: Vec<i32> = tc.draw(
        gs::vecs(gs::integers::<i32>().min_value(-1000).max_value(1000))
            .min_size(1)
            .max_size(32),
    );
    let idx = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(values.len() - 1),
    );
    let delta = tc.draw(gs::integers::<i32>().min_value(-100).max_value(100));

    let Some(layout) = StridedLayout::try_new(ShapeN::new([values.len()]), StridesN::new([1]))
    else {
        unreachable!();
    };
    let Some(view) = ArrayView::try_from_slice(&values, layout, 0) else {
        unreachable!();
    };
    let mut cow: CowArray<'_, OwnedBuf<i32>, _> = CowArray::from_view(view);
    assert!(cow.is_borrowed());

    if let Some(slot) = cow.get_mut(&[idx]) {
        *slot += delta;
    }

    assert!(cow.is_owned());
    assert_eq!(cow.get(&[idx]).copied(), Some(values[idx] + delta));
    assert_eq!(view.collect_ord::<Vec<_>>(Order::RowMajor), values);
}

#[test]
fn cow_array_is_send_and_sync() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    assert_send::<CowArray<'_, OwnedBuf<i32>, StridedLayoutN<2>>>();
    assert_sync::<CowArray<'_, OwnedBuf<i32>, StridedLayoutN<2>>>();
}
