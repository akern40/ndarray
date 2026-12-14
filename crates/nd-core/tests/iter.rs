use hegel::{TestCase, generators as gs};
use nd_core::{Array, ArrayRef, ArrayView, ArrayViewMut};
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{Order, ShapeDyn, ShapeN};
use nd_owned::OwnedBuf;
use nd_storage::PtrCursor;
use nd_strided::{StridedLayout, StridedLayoutN, StridesDyn, StridesN};

#[test]
fn contiguous_iter_yields_memory_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn col_major_iter_enumerates_in_col_major_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter_ord(Order::ColMajor).copied().collect::<Vec<_>>();
    assert_eq!(values, vec![0, 3, 1, 4, 2, 5]);
}

#[test]
fn col_major_indexed_iter_pairs_positions_in_col_major_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let entries = array
        .indexed_iter(Order::ColMajor)
        .map(|(idx, &v)| (idx, v))
        .collect::<Vec<_>>();
    assert_eq!(
        entries,
        vec![
            ([0, 0], 0),
            ([1, 0], 3),
            ([0, 1], 1),
            ([1, 1], 4),
            ([0, 2], 2),
            ([1, 2], 5),
        ]
    );
}

#[test]
fn col_major_iter_of_col_major_contiguous_matches_memory_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([1, 2])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter_ord(Order::ColMajor).copied().collect::<Vec<_>>();
    assert_eq!(values, data);

    let row_major_values = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    assert_eq!(row_major_values, vec![0, 2, 4, 1, 3, 5]);
}

#[test]
fn row_strided_iter_skips_gaps() {
    let data: Vec<_> = (0..10).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let values = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    assert_eq!(values, vec![0, 1, 2, 4, 5, 6]);
}

#[test]
fn reversed_dense_iter_yields_logical_order() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([6]), StridesN::new([-1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 5) else {
        unreachable!()
    };

    let values = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    assert_eq!(values, vec![5, 4, 3, 2, 1, 0]);
}

#[test]
fn zero_stride_iter_preserves_multiplicity() {
    let data: Vec<_> = (0..3).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let mut values = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(values, vec![0, 0, 1, 1, 2, 2]);
}

#[test]
fn construction_rejects_out_of_bounds_positions() {
    let data = [0, 1, 2];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3]), StridesN::new([2])) else {
        unreachable!()
    };
    assert!(ArrayView::try_from_slice(data.as_slice(), layout, 0).is_none());
}

#[test]
fn empty_layout_accepts_boundary_origin() {
    let data = [0, 1, 2];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, data.len()) else {
        unreachable!()
    };
    assert_eq!(array.iter_ord(Order::RowMajor).count(), 0);
}

#[test]
fn fold_matches_next_after_partial_consumption() {
    let data: Vec<_> = (0..10).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };
    let mut iter = array.iter_ord(Order::RowMajor);
    assert_eq!(iter.next().copied(), Some(0));

    let rest = iter.fold(Vec::new(), |mut values, value| {
        values.push(*value);
        values
    });
    assert_eq!(rest, vec![1, 2, 4, 5, 6]);
}

fn bounds(shape: [usize; 2], strides: [isize; 2]) -> (isize, isize) {
    let mut min = 0_isize;
    let mut max = 0_isize;
    for (len, stride) in shape.into_iter().zip(strides) {
        let steps = isize::try_from(len - 1).unwrap_or(isize::MAX);
        let span = steps * stride;
        if stride >= 0 {
            max += span;
        } else {
            min += span;
        }
    }
    (min, max)
}

fn expected_positions(shape: [usize; 2], strides: [isize; 2], origin: usize) -> Vec<usize> {
    let [x_len, y_len] = shape;
    let [x_stride, y_stride] = strides;
    let mut expected = Vec::new();
    for x in 0..x_len {
        for y in 0..y_len {
            let offset = x.cast_signed() * x_stride + y.cast_signed() * y_stride;
            let position = if offset >= 0 {
                origin + usize::try_from(offset).unwrap_or(usize::MAX)
            } else {
                origin - offset.unsigned_abs()
            };
            expected.push(position);
        }
    }
    expected
}

#[hegel::test]
fn iter_preserves_position_multiset(tc: TestCase) {
    let shape: [usize; 2] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(1).max_value(3),
    ));
    let strides: [isize; 2] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let (min, max) = bounds(shape, strides);
    let origin = usize::try_from(-min).unwrap_or(0);
    let data_len = usize::try_from(max - min + 1).unwrap_or(1);
    let data: Vec<_> = (0..data_len).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, origin) else {
        unreachable!()
    };

    let mut actual = array.iter_ord(Order::RowMajor).copied().collect::<Vec<_>>();
    let mut expected = expected_positions(shape, strides, origin);
    actual.sort_unstable();
    expected.sort_unstable();
    assert_eq!(actual, expected);

    let mut folded = array
        .iter_ord(Order::RowMajor)
        .fold(Vec::new(), |mut values, value| {
            values.push(*value);
            values
        });
    folded.sort_unstable();
    assert_eq!(folded, expected);
}

#[test]
fn pointer_traversal_and_collect_work_on_mut_slice_and_rank_zero() {
    let mut data: Vec<u64> = (0..10).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(array) = ArrayViewMut::try_from_slice(data.as_mut_slice(), layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        array.iter_ord(Order::RowMajor).fold(0, |acc, &x| acc + x),
        18
    );
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(Vec::new(), |mut acc, &x| {
                acc.push(x);
                acc
            }),
        vec![0, 1, 2, 4, 5, 6]
    );
    assert_eq!(
        array.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![0, 1, 2, 4, 5, 6]
    );
    assert_eq!(
        (&*array)
            .into_iter_ord(Order::RowMajor)
            .map(|&x| x * 2 + 1)
            .into_iter()
            .collect::<Vec<_>>(),
        vec![1, 3, 5, 9, 11, 13]
    );

    let rank0_data = [42_u64];
    let Some(rank0_layout) = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([]))
    else {
        unreachable!()
    };
    let Some(rank0_array) = ArrayView::try_from_slice(rank0_data.as_slice(), rank0_layout, 0)
    else {
        unreachable!()
    };
    assert_eq!(
        rank0_array
            .iter_ord(Order::RowMajor)
            .fold(0, |acc, &x| acc + x),
        42
    );
    assert_eq!(rank0_array.collect_ord::<Vec<_>>(Order::RowMajor), vec![42]);
    assert_eq!(
        rank0_array
            .into_iter_ord(Order::RowMajor)
            .map(|&x| x + 1)
            .into_iter()
            .collect::<Vec<_>>(),
        vec![43]
    );
}

#[test]
fn pointer_traversal_handles_empty_and_reversed_layouts() {
    let data = [10_u64, 20, 30, 40, 50, 60];
    let Some(empty_layout) = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([3, 1]))
    else {
        unreachable!()
    };
    let Some(empty_array) = ArrayView::try_from_slice(data.as_slice(), empty_layout, data.len())
    else {
        unreachable!()
    };
    let mut visited = 0_usize;
    empty_array.iter_ord(Order::RowMajor).for_each(|_| {
        visited += 1;
    });
    assert_eq!(visited, 0);
    assert_eq!(
        empty_array
            .iter_ord(Order::RowMajor)
            .fold(7, |acc, &x| acc + x),
        7
    );
    assert_eq!(
        empty_array
            .iter_ord(Order::RowMajor)
            .fold(7, |acc, &x| acc + x),
        7
    );
    assert_eq!(
        empty_array.collect_ord::<Vec<_>>(Order::RowMajor),
        Vec::<u64>::new()
    );
    assert_eq!(
        empty_array
            .into_iter_ord(Order::RowMajor)
            .map(|&x| x * 2)
            .into_iter()
            .collect::<Vec<_>>(),
        Vec::<u64>::new()
    );

    let Some(rev_layout) = StridedLayout::try_new(ShapeN::new([6]), StridesN::new([-1])) else {
        unreachable!()
    };
    let Some(rev_array) = ArrayView::try_from_slice(data.as_slice(), rev_layout, 5) else {
        unreachable!()
    };
    assert_eq!(
        rev_array
            .iter_ord(Order::RowMajor)
            .fold(0, |acc, &x| acc + x),
        210
    );
    assert_eq!(
        rev_array
            .iter_ord(Order::RowMajor)
            .fold(Vec::new(), |mut acc, &x| {
                acc.push(x);
                acc
            }),
        vec![60, 50, 40, 30, 20, 10]
    );
    assert_eq!(
        rev_array.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![60, 50, 40, 30, 20, 10]
    );
    assert_eq!(
        rev_array
            .into_iter_ord(Order::RowMajor)
            .map(|&x| x / 10)
            .into_iter()
            .collect::<Vec<_>>(),
        vec![6, 5, 4, 3, 2, 1]
    );
}

#[hegel::test]
fn pointer_traversal_matches_offset_iter_3d(tc: TestCase) {
    let shape: [usize; 3] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(0).max_value(3),
    ));
    let strides: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };
    let (origin, data_len) = match nd_layout::Layout::offset_bounds(&layout) {
        Some((min, max)) => (
            usize::try_from(-min.min(0)).unwrap_or(0),
            usize::try_from(max - min.min(0) + 1).unwrap_or(1),
        ),
        None => (0, 0),
    };
    let data: Vec<u64> = (0..data_len as u64).collect();
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, origin) else {
        unreachable!()
    };

    let expected_ordered: Vec<u64> = array.iter_ord(Order::RowMajor).copied().collect();
    let expected_sum: u64 = expected_ordered.iter().copied().sum();
    let mut expected_sorted = expected_ordered.clone();
    expected_sorted.sort_unstable();

    let mut for_each_values = Vec::new();
    array
        .iter_ord(Order::RowMajor)
        .for_each(|&x| for_each_values.push(x));
    for_each_values.sort_unstable();
    assert_eq!(for_each_values, expected_sorted);

    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc + x),
        expected_sum
    );

    let folded = array
        .iter_ord(Order::RowMajor)
        .fold(Vec::new(), |mut acc, &x| {
            acc.push(x);
            acc
        });
    assert_eq!(folded, expected_ordered);

    assert_eq!(
        array.collect_ord::<Vec<_>>(Order::RowMajor),
        expected_ordered
    );

    let mapped: Vec<u64> = array
        .into_iter_ord(Order::RowMajor)
        .map(|&x| x.wrapping_mul(3).wrapping_add(1))
        .into_iter()
        .collect();
    let expected_mapped: Vec<u64> = expected_ordered
        .iter()
        .map(|&x| x.wrapping_mul(3).wrapping_add(1))
        .collect();
    assert_eq!(mapped, expected_mapped);
}

#[test]
fn pointer_traversal_handles_dynamic_rank_above_twelve() {
    let shape = ShapeDyn::new(&[2; 14]);
    let strides = StridesDyn::new(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
    let Some(layout) = StridedLayout::try_new(shape, strides) else {
        unreachable!()
    };
    let data: Vec<u64> = (1..=8).collect();
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let expected: Vec<u64> = array.iter_ord(Order::RowMajor).copied().collect();
    assert_eq!(expected.len(), 1 << 14);
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_u64, |acc, &x| acc + x),
        expected.iter().copied().sum::<u64>()
    );
    assert_eq!(array.collect_ord::<Vec<_>>(Order::RowMajor), expected);
}

fn sum_erased(arr: &ArrayRef<PtrCursor<u64>, StridedLayoutN<2>>) -> u64 {
    arr.iter_ord(Order::RowMajor).fold(0_u64, |acc, &x| acc + x)
}

fn bump_first(arr: &mut ArrayRef<PtrCursor<u64>, StridedLayoutN<2>>) {
    if let Some(first) = arr.get_mut(&[0, 0]) {
        *first += 10;
    }
}

#[test]
fn owned_array_and_views_erase_to_same_array_ref() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let buf = OwnedBuf::from(vec![1_u64, 2, 3, 4, 5, 6]);
    let Some(mut owned) = Array::try_new(buf, layout, 0) else {
        unreachable!()
    };

    assert_eq!(sum_erased(&owned), 21);
    bump_first(&mut owned);
    assert_eq!(sum_erased(&owned), 31);
    assert_eq!(owned.get(&[0, 0]), Some(&11));

    let view = owned.view();
    assert_eq!(sum_erased(&view), 31);

    let mut view_mut = owned.view_mut();
    bump_first(&mut view_mut);
    assert_eq!(sum_erased(&view_mut), 41);

    let moved = owned;
    assert_eq!(sum_erased(&moved), 41);
    let (owner_back, _) = moved.into_parts();
    assert_eq!(owner_back.into_vec(), vec![21, 2, 3, 4, 5, 6]);
}

#[test]
fn mut_slice_view_and_send_sync_bounds() {
    fn assert_send<T: Send + ?Sized>() {}
    fn assert_sync<T: Sync + ?Sized>() {}

    assert_send::<ArrayRef<PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_sync::<ArrayRef<PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_send::<ArrayView<'_, PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_sync::<ArrayView<'_, PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_send::<ArrayViewMut<'_, PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_sync::<ArrayViewMut<'_, PtrCursor<u64>, StridedLayoutN<2>>>();
    assert_send::<Array<OwnedBuf<u64>, StridedLayoutN<2>>>();
    assert_sync::<Array<OwnedBuf<u64>, StridedLayoutN<2>>>();

    let mut data = [1_u64, 2, 3, 4];
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 2]), StridesN::new([2, 1])) else {
        unreachable!()
    };
    let Some(mut view) = ArrayViewMut::try_from_slice(&mut data, layout, 0) else {
        unreachable!()
    };
    if let Some(cell) = view.get_mut(&[1, 0]) {
        *cell = 99;
    }
    assert_eq!(data, [1, 2, 99, 4]);
}

#[test]
fn non_affine_custom_layout_supports_fold_reduce_for_each_map_and_collect() {
    use nd_layout::{ConstRank, IndexSpace, Layout, Ranked};

    #[derive(Clone, Copy)]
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

    let data = [10_u64, 20, 30, 40, 50, 60];
    let layout = GatherLayout {
        shape: ShapeN::new([4]),
        offsets: [5, 0, 3, 1],
    };
    let Some(view) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    assert_eq!(
        view.iter_ord(Order::RowMajor).fold(0, |acc, &x| acc + x),
        130
    );
    assert_eq!(
        view.iter_ord(Order::RowMajor)
            .fold(Vec::new(), |mut acc, &x| {
                acc.push(x);
                acc
            }),
        vec![60, 10, 40, 20]
    );
    let mut seen = Vec::new();
    view.iter_ord(Order::RowMajor).for_each(|&x| seen.push(x));
    assert_eq!(seen, vec![60, 10, 40, 20]);
    assert_eq!(
        view.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![60, 10, 40, 20]
    );
    assert_eq!(
        view.into_iter_ord(Order::RowMajor)
            .map(|&x| x + 1)
            .into_iter()
            .collect::<Vec<_>>(),
        vec![61, 11, 41, 21]
    );
}

#[test]
fn iter_unord_visits_each_element_exactly_once() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([1, 2])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let mut seen = array.iter_unord().fold(Vec::new(), |mut acc, &x| {
        acc.push(x);
        acc
    });
    seen.sort_unstable();
    assert_eq!(seen, vec![0, 1, 2, 3, 4, 5]);

    let mut collected = array.collect_unord::<Vec<_>>();
    collected.sort_unstable();
    assert_eq!(collected, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn iter_unord_is_deterministic_across_traversals() {
    let data: Vec<_> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([1, 2])) else {
        unreachable!()
    };
    let Some(array) = ArrayView::try_from_slice(data.as_slice(), layout, 0) else {
        unreachable!()
    };

    let first = array.iter_unord().fold(Vec::new(), |mut acc, &x| {
        acc.push(x);
        acc
    });
    let second = array.iter_unord().fold(Vec::new(), |mut acc, &x| {
        acc.push(x);
        acc
    });
    assert_eq!(first, second);
}

#[test]
fn iter_unord_mut_visits_each_element_exactly_once() {
    let mut data: Vec<i32> = (0..6).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([1, 2])) else {
        unreachable!()
    };
    let Some(mut array) = ArrayViewMut::try_from_slice(data.as_mut_slice(), layout, 0) else {
        unreachable!()
    };

    let visited = array.iter_unord_mut().fold(0_usize, |acc, x| {
        *x += 10;
        acc + 1
    });
    assert_eq!(visited, 6);
    assert_eq!(data, vec![10, 11, 12, 13, 14, 15]);
}
