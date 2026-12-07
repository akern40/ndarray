extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use hegel::{TestCase, generators as gs};
use nd_bits::BitSlice;
use nd_core::{Array, ArrayView, ArrayViewMut};
use nd_layout::{InvertAxis, Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_strided::{StridedLayout, StridedLayoutN, StridesN};
use nd_zip::Zip;

#[test]
fn zip_supports_2_and_3_way_mut_views_bits_lanes_and_split_at() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let a = [1_i32, 2, 3, 4, 5, 6];
    let b = [10_i32, 20, 30, 40, 50, 60];
    let mut out = [0_i32; 6];

    let va = ArrayView::try_from_slice(&a, layout, 0).unwrap();
    let vb = ArrayView::try_from_slice(&b, layout, 0).unwrap();
    let vout = ArrayViewMut::try_from_slice(&mut out, layout, 0).unwrap();

    Zip::try_from(vout)
        .unwrap()
        .try_and(va)
        .unwrap()
        .try_and(vb)
        .unwrap()
        .for_each(|dst, x, y| *dst = *x + *y);
    assert_eq!(out, [11, 22, 33, 44, 55, 66]);

    let words = [0b0010_1101_u8];
    let bits = BitSlice::new(&words, 6).unwrap();
    let mask = ArrayView::try_new(&bits, layout, 0).unwrap();
    let masked_sum = Zip::try_from(va)
        .unwrap()
        .try_and(mask)
        .unwrap()
        .fold(0_i32, |acc, x, keep| if keep { acc + *x } else { acc });
    assert_eq!(masked_sum, 1 + 3 + 4 + 6);

    let mut out2 = [0_i32; 6];
    let vout2 = ArrayViewMut::try_from_slice(&mut out2, layout, 0).unwrap();
    let (left, right) = Zip::try_from(vout2)
        .unwrap()
        .try_and(va)
        .unwrap()
        .split_at(1, 1)
        .unwrap();
    left.for_each(|dst, x| *dst = *x * 2);
    right.for_each(|dst, x| *dst = *x * 3);
    assert_eq!(out2, [2, 6, 9, 8, 15, 18]);

    let mut arr = Array::try_new(OwnedBuf::from(vec![0_i32; 6]), layout, 0).unwrap();
    for (dst_lane, src_lane) in arr.lanes_mut(1).unwrap().zip(va.lanes(1).unwrap()) {
        Zip::try_from(dst_lane)
            .unwrap()
            .try_and(src_lane)
            .unwrap()
            .for_each(|d, s| *d = *s + 100);
    }
    assert_eq!(
        arr.iter().copied().collect::<Vec<_>>(),
        vec![101, 102, 103, 104, 105, 106]
    );

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut alias_buf = [0_i32; 3];
    let alias_view = ArrayViewMut::try_from_slice(&mut alias_buf, aliased, 0).unwrap();
    assert!(Zip::try_from(alias_view).is_none());

    let wrong_shape = StridedLayoutN::contiguous(ShapeN::new([3, 2]), Order::RowMajor).unwrap();
    let vw = ArrayView::try_from_slice(&a, wrong_shape, 0).unwrap();
    assert!(Zip::try_from(va).unwrap().try_and(vw).is_none());
}

#[hegel::test]
fn zip_matches_indexed_sum_across_mixed_orders_and_inversions(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(5));
    let invert_b: bool = tc.draw(gs::booleans());

    let n = d0 * d1;
    let a_data: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap_or(0) + 1).collect();
    let b_data: Vec<i32> = (0..n)
        .map(|i| i32::try_from(i).unwrap_or(0) * 3 + 2)
        .collect();

    let la = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), Order::RowMajor).unwrap();
    let lb_base = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), Order::ColMajor).unwrap();
    let (lb, b_zero) = if invert_b {
        let (inv, delta) = lb_base.invert_axis(0).unwrap();
        (inv, usize::try_from(delta).unwrap())
    } else {
        (lb_base, 0)
    };

    let va = ArrayView::try_from_slice(&a_data, la, 0).unwrap();
    let vb = ArrayView::try_from_slice(&b_data, lb, b_zero).unwrap();

    let zipped = Zip::try_from(va)
        .unwrap()
        .try_and(vb)
        .unwrap()
        .fold(0_i32, |acc, x, y| acc + (*x * *y));

    let mut expected = 0_i32;
    for i in 0..d0 {
        for j in 0..d1 {
            expected += *va.get(&[i, j]).unwrap() * *vb.get(&[i, j]).unwrap();
        }
    }
    assert_eq!(zipped, expected);
}
