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
        .into_iter()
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

#[test]
fn zip_supports_indices_and_tile_iter_producers() {
    use nd_layout::Indices;

    let src_data: Vec<i32> = (0..16).collect();
    let mut dst_data = vec![0_i32; 16];
    let layout = StridedLayoutN::contiguous(ShapeN::new([4, 4]), Order::RowMajor).unwrap();

    let src = ArrayView::try_from_slice(&src_data, layout, 0).unwrap();
    let indexed_pairs = Zip::try_from(Indices::new(ShapeN::new([4, 4])))
        .unwrap()
        .try_and(src)
        .unwrap()
        .fold(Vec::new(), |mut acc, idx, &val| {
            acc.push((idx, val));
            acc
        })
        .unwrap();
    let expected: Vec<([usize; 2], i32)> = src.indexed_iter().map(|(idx, &v)| (idx, v)).collect();
    assert_eq!(indexed_pairs, expected);

    let dst = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let (left, right) = Zip::try_from(Indices::new(ShapeN::new([4, 4])))
        .unwrap()
        .try_and(dst)
        .unwrap()
        .split_at(0, 2)
        .unwrap();
    left.for_each(|[r, c], cell| {
        *cell = i32::try_from(r * 100 + c).unwrap_or(0);
    })
    .unwrap();
    right
        .for_each(|[r, c], cell| {
            *cell = i32::try_from(r * 100 + c).unwrap_or(0);
        })
        .unwrap();
    assert_eq!(dst_data[0], 0);
    assert_eq!(dst_data[5], 101);
    assert_eq!(dst_data[10], 202);
    assert_eq!(dst_data[15], 303);

    dst_data.fill(0);
    let mut dst_lanes_view = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    Zip::try_from(dst_lanes_view.axis_mut(1).unwrap().lanes().unwrap())
        .unwrap()
        .try_and(src.axis(1).unwrap().lanes().unwrap())
        .unwrap()
        .for_each(|mut d_lane, s_lane| {
            Zip::try_from(d_lane.view_mut())
                .unwrap()
                .try_and(s_lane)
                .unwrap()
                .for_each(|d, &s| *d = s + 10)
                .unwrap();
        })
        .unwrap();
    assert_eq!(dst_data, (10..26).collect::<Vec<i32>>());

    dst_data.fill(0);
    let mut dst_chunks_view = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let (c_left, c_right) = Zip::try_from(
        dst_chunks_view
            .exact_chunks_mut(&ShapeN::new([2, 2]))
            .unwrap(),
    )
    .unwrap()
    .try_and(src.exact_chunks(&ShapeN::new([2, 2])).unwrap())
    .unwrap()
    .split_at(0, 1)
    .unwrap();
    c_left
        .for_each(|mut dc, sc| {
            Zip::try_from(dc.view_mut())
                .unwrap()
                .try_and(sc)
                .unwrap()
                .for_each(|d, &s| *d = s * 2)
                .unwrap();
        })
        .unwrap();
    c_right
        .for_each(|mut dc, sc| {
            Zip::try_from(dc.view_mut())
                .unwrap()
                .try_and(sc)
                .unwrap()
                .for_each(|d, &s| *d = s * 3)
                .unwrap();
        })
        .unwrap();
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

    let win_sums = Zip::try_from(Indices::new(ShapeN::new([3, 3])))
        .unwrap()
        .try_and(src.windows(&ShapeN::new([2, 2])).unwrap())
        .unwrap()
        .fold(Vec::new(), |mut acc, idx, w| {
            acc.push((idx, w.fold(0_i32, |s, &x| s + x)));
            acc
        })
        .unwrap();
    assert_eq!(win_sums.len(), 9);
    assert_eq!(win_sums[0], ([0, 0], 1 + 4 + 5));
    assert_eq!(win_sums[8], ([2, 2], 10 + 11 + 14 + 15));

    let axis_win_dot = Zip::try_from(src.axis(0).unwrap().windows(2).unwrap())
        .unwrap()
        .try_and(src.axis(0).unwrap().windows(2).unwrap())
        .unwrap()
        .fold(0_i32, |acc, w0, w1| {
            acc + Zip::try_from(w0)
                .unwrap()
                .try_and(w1)
                .unwrap()
                .fold(0_i32, |s, &x, &y| s + x * y)
                .unwrap()
        })
        .unwrap();
    assert!(axis_win_dot > 0);

    let dyn_layout =
        StridedLayoutDyn::contiguous(ShapeDyn::from(vec![4, 4]), Order::RowMajor).unwrap();
    let dyn_view = ArrayView::try_from_slice(&src_data, dyn_layout, 0).unwrap();
    let dyn_count = Zip::try_from(Indices::new(ShapeDyn::from(vec![4, 4])))
        .unwrap()
        .try_and(dyn_view)
        .unwrap()
        .fold(0_usize, |acc, idx, &v| {
            assert_eq!(idx[0] * 4 + idx[1], usize::try_from(v).unwrap_or(0));
            acc + 1
        })
        .unwrap();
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
    let idx_sum = Zip::try_from(Indices::new(ShapeN::new([d0, d1])))
        .unwrap()
        .try_and(src)
        .unwrap()
        .fold(0_i32, |acc, [r, c], &v| {
            assert_eq!(src.get(&[r, c]), Some(&v));
            acc + v
        })
        .unwrap();
    assert_eq!(idx_sum, src.fold(0_i32, |acc, &v| acc + v));

    let mut dst = ArrayViewMut::try_from_slice(&mut dst_data, layout, 0).unwrap();
    let chunk_shape = ShapeN::new([c0, c1]);
    Zip::try_from(dst.exact_chunks_mut(&chunk_shape).unwrap())
        .unwrap()
        .try_and(src.exact_chunks(&chunk_shape).unwrap())
        .unwrap()
        .for_each(|mut dc, sc| {
            Zip::try_from(dc.view_mut())
                .unwrap()
                .try_and(sc)
                .unwrap()
                .for_each(|d, &s| *d = s)
                .unwrap();
        })
        .unwrap();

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
    let r0 = Zip::try_from(Indices::new(ShapeN::new([])))
        .unwrap()
        .try_and(v0)
        .unwrap()
        .fold(0_i32, |acc, [], &v| acc + v)
        .unwrap();
    assert_eq!(r0, 42);

    let unit_layout = StridedLayoutN::contiguous(ShapeN::new([1, 1]), Order::RowMajor).unwrap();
    let vu = ArrayView::try_from_slice(&scalar, unit_layout, 0).unwrap();
    let ru = Zip::try_from(Indices::new(ShapeN::new([1, 1])))
        .unwrap()
        .try_and(vu)
        .unwrap()
        .fold(0_i32, |acc, [r, c], &v| {
            assert_eq!((r, c), (0, 0));
            acc + v
        })
        .unwrap();
    assert_eq!(ru, 42);

    let data: Vec<i32> = (0..24).collect();
    let (l3, origin) = StridedLayoutN::contiguous(ShapeN::new([2, 3, 4]), Order::ColMajor)
        .unwrap()
        .axis(1)
        .unwrap()
        .invert()
        .unwrap();
    let v3 = ArrayView::try_from_slice(&data, l3, origin.cast_unsigned()).unwrap();
    let zip3 = Zip::try_from(Indices::new(ShapeN::new([2, 3, 4])))
        .unwrap()
        .try_and(v3)
        .unwrap();
    let (left, right) = zip3.split_at(2, 2).unwrap();
    let mut seen = Vec::new();
    left.for_each(|coord, &v| {
        assert_eq!(v3.get(&coord), Some(&v));
        seen.push(coord);
    })
    .unwrap();
    right
        .for_each(|coord, &v| {
            assert_eq!(v3.get(&coord), Some(&v));
            seen.push(coord);
        })
        .unwrap();
    seen.sort_unstable();
    seen.dedup();
    assert_eq!(seen.len(), 24);
}
