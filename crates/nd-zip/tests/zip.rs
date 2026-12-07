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
        .for_each(|dst, x, y| *dst = *x + *y)
        .unwrap();
    assert_eq!(out, [11, 22, 33, 44, 55, 66]);

    let words = [0b0010_1101_u8];
    let bits = BitSlice::new(&words, 6).unwrap();
    let mask = ArrayView::try_new(&bits, layout, 0).unwrap();
    let masked_sum = Zip::try_from(va)
        .unwrap()
        .try_and(mask)
        .unwrap()
        .fold(0_i32, |acc, x, keep| if keep { acc + *x } else { acc });
    assert_eq!(masked_sum, Ok(1 + 3 + 4 + 6));

    let mut out2 = [0_i32; 6];
    let vout2 = ArrayViewMut::try_from_slice(&mut out2, layout, 0).unwrap();
    let (left, right) = Zip::try_from(vout2)
        .unwrap()
        .try_and(va)
        .unwrap()
        .split_at(1, 1)
        .unwrap();
    left.for_each(|dst, x| *dst = *x * 2).unwrap();
    right.for_each(|dst, x| *dst = *x * 3).unwrap();
    assert_eq!(out2, [2, 6, 9, 8, 15, 18]);

    let mut arr = Array::try_new(OwnedBuf::from(vec![0_i32; 6]), layout, 0).unwrap();
    for (dst_lane, src_lane) in arr
        .axis_mut(1)
        .unwrap()
        .lanes()
        .unwrap()
        .zip(va.axis(1).unwrap().lanes().unwrap())
    {
        Zip::try_from(dst_lane)
            .unwrap()
            .try_and(src_lane)
            .unwrap()
            .for_each(|d, s| *d = *s + 100)
            .unwrap();
    }
    assert_eq!(
        arr.iter().copied().collect::<Vec<_>>(),
        vec![101, 102, 103, 104, 105, 106]
    );

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut alias_buf = [0_i32; 3];
    let alias_view = ArrayViewMut::try_from_slice(&mut alias_buf, aliased, 0).unwrap();
    assert!(Zip::try_from(alias_view).is_err());

    let wrong_shape = StridedLayoutN::contiguous(ShapeN::new([3, 2]), Order::RowMajor).unwrap();
    let vw = ArrayView::try_from_slice(&a, wrong_shape, 0).unwrap();
    assert!(Zip::try_from(va).unwrap().try_and(vw).is_err());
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
    assert_eq!(zipped, Ok(expected));
}

#[test]
fn zip_flat_twelve_arity_sums_all_inputs() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 2]), Order::RowMajor).unwrap();
    let d0 = [1_i32, 2, 3, 4];
    let d1 = [10_i32, 20, 30, 40];
    let mut out = [0_i32; 4];

    let vo = ArrayViewMut::try_from_slice(&mut out, layout, 0).unwrap();
    let v1 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();
    let v2 = ArrayView::try_from_slice(&d1, layout, 0).unwrap();
    let v3 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();
    let v4 = ArrayView::try_from_slice(&d1, layout, 0).unwrap();
    let v5 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();
    let v6 = ArrayView::try_from_slice(&d1, layout, 0).unwrap();
    let v7 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();
    let v8 = ArrayView::try_from_slice(&d1, layout, 0).unwrap();
    let v9 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();
    let v10 = ArrayView::try_from_slice(&d1, layout, 0).unwrap();
    let v11 = ArrayView::try_from_slice(&d0, layout, 0).unwrap();

    Zip::try_from(vo)
        .unwrap()
        .try_and(v1)
        .unwrap()
        .try_and(v2)
        .unwrap()
        .try_and(v3)
        .unwrap()
        .try_and(v4)
        .unwrap()
        .try_and(v5)
        .unwrap()
        .try_and(v6)
        .unwrap()
        .try_and(v7)
        .unwrap()
        .try_and(v8)
        .unwrap()
        .try_and(v9)
        .unwrap()
        .try_and(v10)
        .unwrap()
        .try_and(v11)
        .unwrap()
        .for_each(|dst, a, b, c, d, e, f, g, h, i, j, k| {
            *dst = a + b + c + d + e + f + g + h + i + j + k;
        })
        .unwrap();

    assert_eq!(out, [56, 112, 168, 224]);
}

#[hegel::test]
fn zip_split_at_matches_whole_fold(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let d1: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(1));
    let axis_len = if axis == 0 { d0 } else { d1 };
    let mid: usize = tc.draw(gs::integers().min_value(0).max_value(axis_len));

    let la = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), Order::RowMajor).unwrap();
    let lb = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), Order::ColMajor).unwrap();
    let n = d0 * d1;
    let a: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap_or(0) + 1).collect();
    let b: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap_or(0) * 2).collect();

    let whole = Zip::try_from(ArrayView::try_from_slice(&a, la, 0).unwrap())
        .unwrap()
        .try_and(ArrayView::try_from_slice(&b, lb, 0).unwrap())
        .unwrap()
        .fold(0_i32, |acc, &x, &y| acc + x * y)
        .unwrap();

    let (left, right) = Zip::try_from(ArrayView::try_from_slice(&a, la, 0).unwrap())
        .unwrap()
        .try_and(ArrayView::try_from_slice(&b, lb, 0).unwrap())
        .unwrap()
        .split_at(axis, mid)
        .unwrap();
    let left_sum = left.fold(0_i32, |acc, &x, &y| acc + x * y).unwrap();
    let right_sum = right.fold(0_i32, |acc, &x, &y| acc + x * y).unwrap();
    assert_eq!(left_sum + right_sum, whole);
}

#[test]
fn zip_works_with_non_affine_custom_layout() {
    use nd_layout::{ConstRank, IndexSpace, Layout, Ranked};

    #[derive(Clone, Copy, Debug)]
    struct GatherLayout {
        shape: ShapeN<1>,
        offsets: [isize; 4],
    }

    impl Ranked for GatherLayout {
        type NDim = ConstRank<1>;

        fn ndim(&self) -> usize {
            1
        }
    }

    impl IndexSpace for GatherLayout {
        type Shape = ShapeN<1>;
        type Index = [usize; 1];

        fn shape(&self) -> &Self::Shape {
            &self.shape
        }

        fn contains(&self, index: &Self::Index) -> bool {
            self.shape.contains(index)
        }
    }

    unsafe impl Layout for GatherLayout {
        type Offsets<'a>
            = core::iter::Copied<core::slice::Iter<'a, isize>>
        where
            Self: 'a;

        type IntoOffsets = core::array::IntoIter<isize, 4>;

        fn offset(&self, index: &Self::Index) -> Option<isize> {
            self.offsets.get(index[0]).copied()
        }

        fn offset_unchecked(&self, index: &Self::Index) -> isize {
            self.offsets[index[0]]
        }

        fn offset_bounds(&self) -> Option<(isize, isize)> {
            Some((0, 5))
        }

        fn is_unique(&self) -> bool {
            true
        }

        fn offsets(&self) -> Self::Offsets<'_> {
            self.offsets.iter().copied()
        }

        fn into_offsets(self) -> Self::IntoOffsets {
            self.offsets.into_iter()
        }
    }

    let src_data = [10_i32, 20, 30, 40, 50, 60];
    let gather = GatherLayout {
        shape: ShapeN::new([4]),
        offsets: [5, 0, 3, 1],
    };
    let mut dst_data = [0_i32; 4];
    let dst_layout = StridedLayoutN::contiguous(ShapeN::new([4]), Order::RowMajor).unwrap();

    let src_view = ArrayView::try_from_slice(&src_data, gather, 0).unwrap();
    let dst_view = ArrayViewMut::try_from_slice(&mut dst_data, dst_layout, 0).unwrap();

    Zip::try_from(dst_view)
        .unwrap()
        .try_and(src_view)
        .unwrap()
        .for_each(|dst, &src| *dst = src * 2)
        .unwrap();
    assert_eq!(dst_data, [120, 20, 80, 40]);

    let gather_b = GatherLayout {
        shape: ShapeN::new([4]),
        offsets: [1, 2, 4, 0],
    };
    let va = ArrayView::try_from_slice(&src_data, gather, 0).unwrap();
    let vb = ArrayView::try_from_slice(&src_data, gather_b, 0).unwrap();
    let dot = Zip::try_from(va)
        .unwrap()
        .try_and(vb)
        .unwrap()
        .fold(0_i32, |acc, &x, &y| acc + x * y)
        .unwrap();
    assert_eq!(dot, 60 * 20 + 10 * 30 + 40 * 50 + 20 * 10);
}
