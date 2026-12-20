extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use hegel::{TestCase, generators as gs};
use nd_bits::BitSlice;
use nd_core::{Array, ArrayView, ArrayViewMut, CoBroadcastViews, CoBroadcastViewsTo};
use nd_iter::IntoNdIter;
use nd_layout::{InvertAxis, Layout, Order, ShapeN};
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

    Zip::from(vout)
        .and(va)
        .and(vb)
        .iter_ord(Order::RowMajor)
        .for_each(|dst, x, y| *dst = *x + *y);
    assert_eq!(out, [11, 22, 33, 44, 55, 66]);

    let words = [0b0010_1101_u8];
    let bits = BitSlice::new(&words, 6).unwrap();
    let mask = ArrayView::try_new(&bits, layout, 0).unwrap();
    let masked_sum = Zip::from(va)
        .and(mask)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, x, keep| if keep { acc + *x } else { acc });
    assert_eq!(masked_sum, 1 + 3 + 4 + 6);

    let mut out2 = [0_i32; 6];
    let vout2 = ArrayViewMut::try_from_slice(&mut out2, layout, 0).unwrap();
    let (left, right) = Zip::from(vout2).and(va).split_at(1, 1);
    left.iter_ord(Order::RowMajor)
        .for_each(|dst, x| *dst = *x * 2);
    right
        .iter_ord(Order::RowMajor)
        .for_each(|dst, x| *dst = *x * 3);
    assert_eq!(out2, [2, 6, 9, 8, 15, 18]);

    let mut arr = Array::try_new(OwnedBuf::from(vec![0_i32; 6]), layout, 0).unwrap();
    for (dst_lane, src_lane) in arr
        .axis_mut(1)
        .lanes()
        .into_iter_in(Order::RowMajor)
        .zip(va.axis(1).lanes().into_iter_in(Order::RowMajor))
    {
        Zip::from(dst_lane)
            .and(src_lane)
            .iter_ord(Order::RowMajor)
            .for_each(|d, s| *d = *s + 100);
    }
    assert_eq!(
        arr.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>(),
        vec![101, 102, 103, 104, 105, 106]
    );

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut alias_buf = [0_i32; 3];
    assert!(ArrayViewMut::try_from_slice(&mut alias_buf, aliased, 0).is_none());

    let wrong_shape = StridedLayoutN::contiguous(ShapeN::new([3, 2]), Order::RowMajor).unwrap();
    let vw = ArrayView::try_from_slice(&a, wrong_shape, 0).unwrap();
    assert!(Zip::from(va).try_and(vw).is_err());
    assert!(Zip::from(va).try_split_at(2, 0).is_none());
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

    let zipped = Zip::from(va)
        .and(vb)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, x, y| acc + (*x * *y));

    let mut expected = 0_i32;
    for i in 0..d0 {
        for j in 0..d1 {
            expected += *va.get(&[i, j]).unwrap() * *vb.get(&[i, j]).unwrap();
        }
    }
    assert_eq!(zipped, expected);
}

#[test]
fn zip_fold_visits_in_canonical_logical_order() {
    for order in [Order::RowMajor, Order::ColMajor] {
        let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), order).unwrap();
        let mut data = [0_i32; 6];
        for i in 0..2_usize {
            for j in 0..3_usize {
                let offset = usize::try_from(layout.offset(&[i, j]).unwrap()).unwrap();
                data[offset] = i32::try_from(i * 10 + j).unwrap();
            }
        }
        let v = ArrayView::try_from_slice(&data, layout, 0).unwrap();
        let mut visited = Vec::new();
        Zip::from(v)
            .iter_ord(Order::RowMajor)
            .fold((), |(), &x| visited.push(x));
        assert_eq!(visited, vec![0, 1, 2, 10, 11, 12]);
    }
}

#[hegel::test]
fn zip_of_broadcast_views_matches_an_outer_difference(tc: TestCase) {
    let m = tc.draw(gs::integers::<usize>().max_value(12));
    let n = tc.draw(gs::integers::<usize>().max_value(12));
    let col: Vec<i16> = (0..m).map(|_| tc.draw(gs::integers())).collect();
    let row: Vec<i16> = (0..n).map(|_| tc.draw(gs::integers())).collect();
    let col_shape = ShapeN::new([m, 1]);
    let row_shape = ShapeN::new([n]);
    let col_layout = StridedLayoutN::row_major(col_shape).unwrap();
    let row_layout = StridedLayoutN::row_major(row_shape).unwrap();
    let col = ArrayView::try_from_slice(&col, col_layout, 0).unwrap();
    let row = ArrayView::try_from_slice(&row, row_layout, 0).unwrap();
    let (broadcast_col, broadcast_row) =
        CoBroadcastViewsTo::<ShapeN<2>>::co_broadcast_to((col, row)).unwrap();
    let actual: Vec<_> = Zip::from(broadcast_col)
        .and(broadcast_row)
        .into_iter_ord(Order::RowMajor)
        .into_iter()
        .map(|(&a, &b)| i32::from(a) - i32::from(b))
        .collect();
    let mut expected = Vec::new();
    for i in 0..m {
        for j in 0..n {
            expected
                .push(i32::from(*col.get(&[i, 0]).unwrap()) - i32::from(*row.get(&[j]).unwrap()));
        }
    }
    assert_eq!(actual, expected);
}

#[hegel::test]
fn zip_of_three_co_broadcast_views_matches_projected_indices(tc: TestCase) {
    let m = tc.draw(gs::integers::<usize>().max_value(8));
    let n = tc.draw(gs::integers::<usize>().max_value(8));
    let p = if tc.draw(gs::booleans()) { 1 } else { m };
    let q = if tc.draw(gs::booleans()) { 1 } else { n };
    let col_data: Vec<i16> = (0..m).map(|_| tc.draw(gs::integers())).collect();
    let row_data: Vec<i16> = (0..n).map(|_| tc.draw(gs::integers())).collect();
    let bias_data: Vec<i16> = (0..p * q).map(|_| tc.draw(gs::integers())).collect();
    let col_layout = StridedLayoutN::row_major(ShapeN::new([m, 1])).unwrap();
    let row_layout = StridedLayoutN::row_major(ShapeN::new([1, n])).unwrap();
    let bias_layout = StridedLayoutN::row_major(ShapeN::new([p, q])).unwrap();
    let col = ArrayView::try_from_slice(&col_data, col_layout, 0).unwrap();
    let row = ArrayView::try_from_slice(&row_data, row_layout, 0).unwrap();
    let bias = ArrayView::try_from_slice(&bias_data, bias_layout, 0).unwrap();
    let (a, b, c) = (col, row, bias).co_broadcast().unwrap();
    let actual: Vec<_> = Zip::from(a)
        .and(b)
        .and(c)
        .into_iter_ord(Order::RowMajor)
        .into_iter()
        .map(|(&x, &y, &z)| i32::from(x) * i32::from(y) + i32::from(z))
        .collect();
    let mut expected = Vec::new();
    for i in 0..m {
        for j in 0..n {
            let x = col.get(&[i, 0]).unwrap();
            let y = row.get(&[0, j]).unwrap();
            let z = bias
                .get(&[if p == 1 { 0 } else { i }, if q == 1 { 0 } else { j }])
                .unwrap();
            expected.push(i32::from(*x) * i32::from(*y) + i32::from(*z));
        }
    }
    assert_eq!(actual, expected);
}

#[test]
fn co_broadcast_views_rejects_conflict_and_axis_product_overflow() {
    let left = StridedLayoutN::row_major(ShapeN::new([2])).unwrap();
    let right = StridedLayoutN::row_major(ShapeN::new([3])).unwrap();
    let left = ArrayView::try_from_slice(&[0; 2], left, 0).unwrap();
    let right = ArrayView::try_from_slice(&[0; 3], right, 0).unwrap();
    assert!((left, right).co_broadcast().is_none());

    let wide = StridedLayoutN::try_new(
        ShapeN::new([isize::MAX.unsigned_abs(), 0, 1]),
        StridesN::new([0; 3]),
    )
    .unwrap();
    let tall = StridedLayoutN::try_new(ShapeN::new([1, 0, 2]), StridesN::new([0; 3])).unwrap();
    let empty: &[i32] = &[];
    let wide = ArrayView::try_from_slice(empty, wide, 0).unwrap();
    let tall = ArrayView::try_from_slice(empty, tall, 0).unwrap();
    assert!((wide, tall).co_broadcast().is_none());
}

#[test]
fn zip_fold_visits_in_col_major_logical_order() {
    for order in [Order::RowMajor, Order::ColMajor] {
        let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), order).unwrap();
        let mut data = [0_i32; 6];
        for i in 0..2_usize {
            for j in 0..3_usize {
                let offset = usize::try_from(layout.offset(&[i, j]).unwrap()).unwrap();
                data[offset] = i32::try_from(i * 10 + j).unwrap();
            }
        }
        let v = ArrayView::try_from_slice(&data, layout, 0).unwrap();
        let mut visited = Vec::new();
        Zip::from(v)
            .iter_ord(Order::ColMajor)
            .fold((), |(), &x| visited.push(x));
        assert_eq!(visited, vec![0, 10, 1, 11, 2, 12]);
    }
}

#[test]
fn zip_fold_col_major_pairs_producers_correctly() {
    let row_layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let col_layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::ColMajor).unwrap();
    let mut a_data = [0_i32; 6];
    let mut b_data = [0_i32; 6];
    for i in 0..2_usize {
        for j in 0..3_usize {
            let value = i32::try_from(i * 10 + j).unwrap();
            a_data[usize::try_from(row_layout.offset(&[i, j]).unwrap()).unwrap()] = value;
            b_data[usize::try_from(col_layout.offset(&[i, j]).unwrap()).unwrap()] = value;
        }
    }
    let va = ArrayView::try_from_slice(&a_data, row_layout, 0).unwrap();
    let vb = ArrayView::try_from_slice(&b_data, col_layout, 0).unwrap();
    let mut pairs = Vec::new();
    Zip::from(va)
        .and(vb)
        .iter_ord(Order::ColMajor)
        .fold((), |(), &x, &y| {
            pairs.push((x, y));
        });
    assert_eq!(
        pairs,
        vec![(0, 0), (10, 10), (1, 1), (11, 11), (2, 2), (12, 12)]
    );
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

    Zip::from(vo)
        .and(v1)
        .and(v2)
        .and(v3)
        .and(v4)
        .and(v5)
        .and(v6)
        .and(v7)
        .and(v8)
        .and(v9)
        .and(v10)
        .and(v11)
        .iter_ord(Order::RowMajor)
        .for_each(|dst, a, b, c, d, e, f, g, h, i, j, k| {
            *dst = a + b + c + d + e + f + g + h + i + j + k;
        });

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

    let whole = Zip::from(ArrayView::try_from_slice(&a, la, 0).unwrap())
        .and(ArrayView::try_from_slice(&b, lb, 0).unwrap())
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, &x, &y| acc + x * y);

    let (left, right) = Zip::from(ArrayView::try_from_slice(&a, la, 0).unwrap())
        .and(ArrayView::try_from_slice(&b, lb, 0).unwrap())
        .split_at(axis, mid);
    let left_sum = left
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, &x, &y| acc + x * y);
    let right_sum = right
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, &x, &y| acc + x * y);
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

        fn offsets(&self, _order: Order) -> Self::Offsets<'_> {
            self.offsets.iter().copied()
        }

        fn into_offsets(self, _order: Order) -> Self::IntoOffsets {
            self.offsets.into_iter()
        }

        fn fold_unordered_runs<B, F>(&self, init: B, mut f: F) -> B
        where
            F: FnMut(B, isize, usize, isize) -> B,
        {
            self.offsets
                .iter()
                .copied()
                .fold(init, |acc, offset| f(acc, offset, 1, 1))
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

    Zip::from(dst_view)
        .and(src_view)
        .iter_ord(Order::RowMajor)
        .for_each(|dst, &src| *dst = src * 2);
    assert_eq!(dst_data, [120, 20, 80, 40]);

    let gather_b = GatherLayout {
        shape: ShapeN::new([4]),
        offsets: [1, 2, 4, 0],
    };
    let va = ArrayView::try_from_slice(&src_data, gather, 0).unwrap();
    let vb = ArrayView::try_from_slice(&src_data, gather_b, 0).unwrap();
    let dot = Zip::from(va)
        .and(vb)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, &x, &y| acc + x * y);
    assert_eq!(dot, 60 * 20 + 10 * 30 + 40 * 50 + 20 * 10);
}

#[test]
fn zip_supports_indices_and_tile_iter_producers() {
    use nd_layout::Indices;

    let src_data: Vec<i32> = (0..16).collect();
    let mut dst_data = vec![0_i32; 16];
    let layout = StridedLayoutN::contiguous(ShapeN::new([4, 4]), Order::RowMajor).unwrap();

    let src = ArrayView::try_from_slice(&src_data, layout, 0).unwrap();
    let indexed_pairs = Zip::from(Indices::new(ShapeN::new([4, 4])))
        .and(src)
        .iter_ord(Order::RowMajor)
        .fold(Vec::new(), |mut acc, idx, &val| {
            acc.push((idx, val));
            acc
        });
    let expected: Vec<([usize; 2], i32)> = src
        .indexed_iter(Order::RowMajor)
        .map(|(idx, &v)| (idx, v))
        .collect();
    assert_eq!(indexed_pairs, expected);

    let dst = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let (left, right) = Zip::from(Indices::new(ShapeN::new([4, 4])))
        .and(dst)
        .split_at(0, 2);
    left.iter_ord(Order::RowMajor).for_each(|[r, c], cell| {
        *cell = i32::try_from(r * 100 + c).unwrap_or(0);
    });
    right.iter_ord(Order::RowMajor).for_each(|[r, c], cell| {
        *cell = i32::try_from(r * 100 + c).unwrap_or(0);
    });
    assert_eq!(dst_data[0], 0);
    assert_eq!(dst_data[5], 101);
    assert_eq!(dst_data[10], 202);
    assert_eq!(dst_data[15], 303);

    dst_data.fill(0);
    let mut dst_lanes_view = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    Zip::from(dst_lanes_view.axis_mut(1).lanes())
        .and(src.axis(1).lanes())
        .iter_ord(Order::RowMajor)
        .for_each(|mut d_lane, s_lane| {
            Zip::from(d_lane.view_mut())
                .and(s_lane)
                .iter_ord(Order::RowMajor)
                .for_each(|d, &s| *d = s + 10);
        });
    assert_eq!(dst_data, (10..26).collect::<Vec<i32>>());

    dst_data.fill(0);
    let mut dst_chunks_view = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let (c_left, c_right) = Zip::from(dst_chunks_view.exact_chunks_mut(&ShapeN::new([2, 2])))
        .and(src.exact_chunks(&ShapeN::new([2, 2])))
        .split_at(0, 1);
    c_left.iter_ord(Order::RowMajor).for_each(|mut dc, sc| {
        Zip::from(dc.view_mut())
            .and(sc)
            .iter_ord(Order::RowMajor)
            .for_each(|d, &s| *d = s * 2);
    });
    c_right.iter_ord(Order::RowMajor).for_each(|mut dc, sc| {
        Zip::from(dc.view_mut())
            .and(sc)
            .iter_ord(Order::RowMajor)
            .for_each(|d, &s| *d = s * 3);
    });
    assert_eq!(dst_data[0], 0);
    assert_eq!(dst_data[5], 10);
    assert_eq!(dst_data[8], 24);
    assert_eq!(dst_data[15], 45);
}

#[test]
fn zip_supports_window_tile_producers_and_dyn_indices() {
    use nd_layout::{Indices, ShapeDyn};
    use nd_strided::StridedLayoutDyn;

    let src_data: Vec<i32> = (0..16).collect();
    let layout = StridedLayoutN::contiguous(ShapeN::new([4, 4]), Order::RowMajor).unwrap();
    let src = ArrayView::try_from_slice(&src_data, layout, 0).unwrap();

    let win_sums = Zip::from(Indices::new(ShapeN::new([3, 3])))
        .and(src.windows(&ShapeN::new([2, 2])))
        .iter_ord(Order::RowMajor)
        .fold(Vec::new(), |mut acc, idx, w| {
            acc.push((idx, w.iter_ord(Order::RowMajor).sum::<i32>()));
            acc
        });
    assert_eq!(win_sums.len(), 9);
    assert_eq!(win_sums[0], ([0, 0], 1 + 4 + 5));
    assert_eq!(win_sums[8], ([2, 2], 10 + 11 + 14 + 15));

    let axis_win_dot = Zip::from(src.axis(0).windows(2))
        .and(src.axis(0).windows(2))
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, w0, w1| {
            acc + Zip::from(w0)
                .and(w1)
                .iter_ord(Order::RowMajor)
                .fold(0_i32, |s, &x, &y| s + x * y)
        });
    assert!(axis_win_dot > 0);

    let dyn_layout =
        StridedLayoutDyn::contiguous(ShapeDyn::from(vec![4, 4]), Order::RowMajor).unwrap();
    let dyn_view = ArrayView::try_from_slice(&src_data, dyn_layout, 0).unwrap();
    let dyn_count = Zip::from(Indices::new(ShapeDyn::from(vec![4, 4])))
        .and(dyn_view)
        .iter_ord(Order::RowMajor)
        .fold(0_usize, |acc, idx, &v| {
            assert_eq!(idx[0] * 4 + idx[1], usize::try_from(v).unwrap_or(0));
            acc + 1
        });
    assert_eq!(dyn_count, 16);
}

#[hegel::test]
fn zip_tile_producers_and_indices_match_reference(tc: TestCase) {
    use nd_layout::Indices;

    let d0: usize = tc.draw(gs::integers().min_value(2).max_value(6));
    let d1: usize = tc.draw(gs::integers().min_value(2).max_value(6));
    let c0: usize = tc.draw(gs::integers().min_value(1).max_value(3));
    let c1: usize = tc.draw(gs::integers().min_value(1).max_value(3));
    let col_major: bool = tc.draw(gs::booleans());

    let order = if col_major {
        Order::ColMajor
    } else {
        Order::RowMajor
    };
    let layout = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), order).unwrap();
    let src_data: Vec<i32> = (0..(d0 * d1))
        .map(|i| i32::try_from(i).unwrap_or(0) + 1)
        .collect();
    let mut dst_data = vec![0_i32; d0 * d1];

    let src = ArrayView::try_from_slice(&src_data, layout, 0).unwrap();
    let idx_sum = Zip::from(Indices::new(ShapeN::new([d0, d1])))
        .and(src)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, [r, c], &v| {
            assert_eq!(src.get(&[r, c]), Some(&v));
            acc + v
        });
    assert_eq!(idx_sum, src.iter_ord(Order::RowMajor).sum::<i32>());

    let mut dst = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let chunk_shape = ShapeN::new([c0, c1]);
    Zip::from(dst.exact_chunks_mut(&chunk_shape))
        .and(src.exact_chunks(&chunk_shape))
        .iter_ord(Order::RowMajor)
        .for_each(|mut dc, sc| {
            Zip::from(dc.view_mut())
                .and(sc)
                .iter_ord(Order::RowMajor)
                .for_each(|d, &s| *d = s);
        });

    let covered_rows = (d0 / c0) * c0;
    let covered_cols = (d1 / c1) * c1;
    let dst_check = ArrayView::try_from_slice(&dst_data, layout, 0).unwrap();
    for r in 0..covered_rows {
        for c in 0..covered_cols {
            assert_eq!(dst_check.get(&[r, c]), src.get(&[r, c]));
        }
    }
}

#[test]
fn zip_indices_lockstep_handles_rank0_unit_3d_inverted_and_split() {
    use nd_layout::{Indices, SelectAxis};

    let scalar = [42_i32];
    let l0 = StridedLayoutN::contiguous(ShapeN::new([]), Order::RowMajor).unwrap();
    let v0 = ArrayView::try_from_slice(&scalar, l0, 0).unwrap();
    let r0 = Zip::from(Indices::new(ShapeN::new([])))
        .and(v0)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, [], &v| acc + v);
    assert_eq!(r0, 42);

    let unit_layout = StridedLayoutN::contiguous(ShapeN::new([1, 1]), Order::RowMajor).unwrap();
    let vu = ArrayView::try_from_slice(&scalar, unit_layout, 0).unwrap();
    let ru = Zip::from(Indices::new(ShapeN::new([1, 1])))
        .and(vu)
        .iter_ord(Order::RowMajor)
        .fold(0_i32, |acc, [r, c], &v| {
            assert_eq!((r, c), (0, 0));
            acc + v
        });
    assert_eq!(ru, 42);

    let data: Vec<i32> = (0..24).collect();
    let (l3, origin) = StridedLayoutN::contiguous(ShapeN::new([2, 3, 4]), Order::ColMajor)
        .unwrap()
        .axis(1)
        .unwrap()
        .invert()
        .unwrap();
    let v3 = ArrayView::try_from_slice(&data, l3, origin.cast_unsigned()).unwrap();
    let zip3 = Zip::from(Indices::new(ShapeN::new([2, 3, 4]))).and(v3);
    let (left, right) = zip3.split_at(2, 2);
    let mut seen = Vec::new();
    left.iter_ord(Order::RowMajor).for_each(|coord, &v| {
        assert_eq!(v3.get(&coord), Some(&v));
        seen.push(coord);
    });
    right.iter_ord(Order::RowMajor).for_each(|coord, &v| {
        assert_eq!(v3.get(&coord), Some(&v));
        seen.push(coord);
    });
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 24);
}

#[test]
fn zip_iter_unord_preserves_index_pairing() {
    let src_data: Vec<i32> = (0..6).collect();
    let src_layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::ColMajor).unwrap();
    let src = ArrayView::try_from_slice(&src_data, src_layout, 0).unwrap();

    let mut dst_data = [0_i32; 6];
    let dst_layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let dst = ArrayViewMut::try_from_slice(&mut dst_data, dst_layout, 0).unwrap();

    Zip::from(dst)
        .and(src)
        .iter_unord()
        .for_each(|dst, &src| *dst = src * 2);
    assert_eq!(dst_data, [0, 4, 8, 2, 6, 10]);
}

#[test]
fn zip_iter_unord_visits_each_index_exactly_once() {
    use nd_layout::Indices;

    let data: Vec<i32> = (0..6).collect();
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();

    let mut seen = Vec::new();
    Zip::from(Indices::new(ShapeN::new([2, 3])))
        .and(view)
        .iter_unord()
        .for_each(|coord, &v| {
            assert_eq!(view.get(&coord), Some(&v));
            seen.push(coord);
        });
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 6);
}

#[test]
fn zip_iter_unord_fold_matches_ordered_result() {
    let data: Vec<i32> = (0..6).collect();
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::ColMajor).unwrap();
    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();

    let ordered = Zip::from(view)
        .iter_ord(Order::RowMajor)
        .fold(0, |acc, &v| acc + v);
    let unordered = Zip::from(view).iter_unord().fold(0, |acc, &v| acc + v);
    assert_eq!(ordered, unordered);
}
