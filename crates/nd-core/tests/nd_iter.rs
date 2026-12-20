use core::mem::MaybeUninit;

use nd_core::{Array, ArrayView, ArrayViewMut};
use nd_iter::{CollectError, IntoNdIter, NdIter, OrderedNdIter};
use nd_layout::{Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_strided::StridedLayoutN;

fn make_2d(data: Vec<i32>, shape: [usize; 2]) -> Array<OwnedBuf<i32>, StridedLayoutN<2>> {
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new(shape)) else {
        unreachable!()
    };
    Array::try_new(OwnedBuf::from_vec(data), layout, 0).unwrap_or_else(|| unreachable!())
}

fn make_1d(data: Vec<i32>) -> Array<OwnedBuf<i32>, StridedLayoutN<1>> {
    let len = data.len();
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new([len])) else {
        unreachable!()
    };
    Array::try_new(OwnedBuf::from_vec(data), layout, 0).unwrap_or_else(|| unreachable!())
}

#[test]
fn array_borrow_and_view_ord_unord() {
    let arr = make_2d(vec![1, 2, 3, 4, 5, 6], [2, 3]);

    // Borrow (&ArrayRef) via IntoNdIter
    let rm: Vec<i32> = (&*arr)
        .into_iter_ord(Order::RowMajor)
        .map(|&x| x * 2)
        .into_iter()
        .collect();
    assert_eq!(rm, vec![2, 4, 6, 8, 10, 12]);

    // Owned view (ArrayView) via IntoNdIter with ColMajor chosen once at entry
    let cm: Vec<([usize; 2], i32)> = arr
        .view()
        .into_iter_ord(Order::ColMajor)
        .map(|&x| x + 10)
        .indexed()
        .into_iter()
        .collect();
    assert_eq!(
        cm,
        vec![
            ([0, 0], 11),
            ([1, 0], 14),
            ([0, 1], 12),
            ([1, 1], 15),
            ([0, 2], 13),
            ([1, 2], 16),
        ]
    );
    assert_eq!(
        arr.view().into_iter_ord(Order::ColMajor).order(),
        Order::ColMajor
    );

    // Unordered fold & collect_flat on a col-major (transposed) view
    let cm_layout = StridedLayoutN::col_major(ShapeN::new([3, 2])).unwrap();
    let t = ArrayView::try_from_slice(arr.owner().as_slice(), cm_layout, 0).unwrap();
    let sum = t.into_iter_unord().fold(0, |acc, &x| acc + x);
    assert_eq!(sum, 21);

    let row_layout = StridedLayoutN::row_major(ShapeN::new([3, 2])).unwrap();
    let mut flat_rm = vec![0; 6];
    t.into_iter_unord()
        .map(|&x| x * 10)
        .try_scatter_into(&mut flat_rm, &row_layout)
        .unwrap();
    assert_eq!(flat_rm, vec![10, 40, 20, 50, 30, 60]);
}

#[test]
fn array_mut_and_nd_sink() {
    let mut arr = make_2d(vec![1, 2, 3, 4, 5, 6], [2, 3]);
    (&mut *arr).into_iter_unord().for_each(|x| *x *= 2);
    assert_eq!(arr.owner().as_slice(), &[2, 4, 6, 8, 10, 12]);

    // Col-major source (shape [3, 2]) collected into a row-major [3, 2] destination via unordered traversal
    let cm_layout = StridedLayoutN::col_major(ShapeN::new([3, 2])).unwrap();
    let t = ArrayView::try_from_slice(arr.owner().as_slice(), cm_layout, 0).unwrap();
    let mut dst = make_2d(vec![0; 6], [3, 2]);
    t.into_iter_unord()
        .map(|&x| x + 1)
        .try_collect_into(&mut *dst)
        .unwrap();
    assert_eq!(dst.owner().as_slice(), &[3, 9, 5, 11, 7, 13]);

    // Shape mismatch returns Err(CollectError::ShapeMismatch)
    let mut wrong = make_2d(vec![0; 6], [2, 3]);
    assert_eq!(
        t.into_iter_unord()
            .copied_map()
            .try_collect_into(&mut *wrong),
        Err(CollectError::ShapeMismatch)
    );

    // NdSinkUninit on an uninitialized ArrayViewMut<PtrCursor<MaybeUninit<String>>, _>
    let mut buf: Vec<MaybeUninit<String>> = (0..6).map(|_| MaybeUninit::uninit()).collect();
    let layout = StridedLayoutN::row_major(ShapeN::new([3, 2])).unwrap();
    let uninit_view = ArrayViewMut::try_from_slice(&mut buf, layout, 0).unwrap();
    let init_view = t
        .into_iter_unord()
        .map(|&x| format!("n{x}"))
        .try_collect_into_uninit(uninit_view)
        .unwrap();
    let collected: Vec<String> = init_view
        .into_iter_ord(Order::RowMajor)
        .map(|s| s.clone())
        .into_iter()
        .collect();
    assert_eq!(collected, vec!["n2", "n8", "n4", "n10", "n6", "n12"]);
    for slot in &mut buf {
        // SAFETY: `try_collect_into_uninit` initialized every slot in `buf`.
        unsafe { slot.assume_init_drop() };
    }
}

trait CopiedMapExt: NdIter {
    fn copied_map<'a, T: Copy + 'a>(self) -> nd_iter::Map<Self, fn(&'a T) -> T>
    where
        Self: NdIter<Item = &'a T>,
    {
        self.map(|x| *x)
    }
}
impl<I: NdIter> CopiedMapExt for I {}

#[test]
fn array_split_nd_iter() {
    let arr = make_2d(vec![1, 2, 3, 4, 5, 6, 7, 8], [2, 4]);
    let (left, right) = arr
        .view()
        .into_iter_ord(Order::RowMajor)
        .axis(1)
        .and_then(|ax| ax.split_at(2))
        .unwrap();
    let l: Vec<i32> = left.into_iter().copied().collect();
    let r: Vec<i32> = right.into_iter().copied().collect();
    assert_eq!(l, vec![1, 2, 5, 6]);
    assert_eq!(r, vec![3, 4, 7, 8]);

    let (ul, ur) = arr
        .view()
        .into_iter_unord()
        .axis(0)
        .and_then(|ax| ax.split_at(1))
        .unwrap();
    assert_eq!(ul.fold(0, |a, &x| a + x), 10);
    assert_eq!(ur.fold(0, |a, &x| a + x), 26);
}

#[test]
fn array_1d_degenerate_order_and_into_iterator() {
    let mut arr = make_1d(vec![10, 20, 30, 40]);

    let mut sum = 0;
    for &x in &*arr {
        sum += x;
    }
    assert_eq!(sum, 100);

    for x in &mut *arr {
        *x += 1;
    }
    assert_eq!(
        arr.iter().copied().collect::<Vec<_>>(),
        vec![11, 21, 31, 41]
    );

    // 1D ArrayView IntoIterator + 1D FromNdIter for Vec
    let from_view: Vec<i32> = arr.view().into_iter().copied().collect();
    assert_eq!(from_view, vec![11, 21, 31, 41]);

    let from_unord: Vec<i32> = arr.view().into_iter_unord().map(|&x| x * 2).collect();
    assert_eq!(from_unord, vec![22, 42, 62, 82]);

    // 1D slice sink
    let mut slice_dst = [0i32; 4];
    arr.view()
        .into_iter_unord()
        .map(|&x| x - 1)
        .try_collect_into(&mut slice_dst[..])
        .unwrap();
    assert_eq!(slice_dst, [10, 20, 30, 40]);
}

#[test]
fn unordered_indexed_walks_true_memory_order_for_col_major_and_inverted() {
    // 1. Col-major [3, 2] array: memory holds [10, 20, 30, 40, 50, 60] with strides [1, 3].
    // True unordered traversal must walk axis 0 innermost (col-major order), NOT row-major!
    let data = [10, 20, 30, 40, 50, 60];
    let cm_layout = StridedLayoutN::col_major(ShapeN::new([3, 2])).unwrap();
    let cm_view = ArrayView::try_from_slice(&data, cm_layout, 0).unwrap();

    let mut visited = Vec::new();
    cm_view
        .into_iter_unord()
        .for_each_indexed(|&idx, &val| visited.push((idx, val)));
    assert_eq!(
        visited,
        vec![
            ([0, 0], 10),
            ([1, 0], 20),
            ([2, 0], 30),
            ([0, 1], 40),
            ([1, 1], 50),
            ([2, 1], 60),
        ]
    );

    // 2. Inverted axis-1 (negative stride) [2, 3] array:
    // Logical rows are [3, 2, 1] and [6, 5, 4] backed by [1, 2, 3, 4, 5, 6] with strides [3, -1] at origin 2.
    // True unordered traversal flips the negative stride to walk memory forward: 1, 2, 3, 4, 5, 6
    // corresponding to logical coords [0,2], [0,1], [0,0], [1,2], [1,1], [1,0].
    let rev_data = [1, 2, 3, 4, 5, 6];
    let inv_layout =
        StridedLayoutN::try_new(ShapeN::new([2, 3]), nd_strided::StridesN::new([3, -1])).unwrap();
    let inv_view = ArrayView::try_from_slice(&rev_data, inv_layout, 2).unwrap();

    let mut inv_visited = Vec::new();
    inv_view
        .into_iter_unord()
        .for_each_indexed(|&idx, &val| inv_visited.push((idx, val)));
    assert_eq!(
        inv_visited,
        vec![
            ([0, 2], 1),
            ([0, 1], 2),
            ([0, 0], 3),
            ([1, 2], 4),
            ([1, 1], 5),
            ([1, 0], 6),
        ]
    );
}

#[test]
fn subarray_tiles_lanes_chunks_windows() {
    let mut arr = make_2d((1..=16).collect(), [4, 4]);

    // 1D lanes -> nested 1D IntoIterator!
    let row_sums: Vec<i32> = arr
        .axis(1)
        .lanes()
        .into_iter_ord(Order::RowMajor)
        .map(|lane| lane.into_iter().copied().sum::<i32>())
        .into_iter()
        .collect();
    assert_eq!(row_sums, vec![10, 26, 42, 58]);

    // 2D exact chunks -> ordered ColMajor with .indexed() and nested IntoNdIter
    let chunk_shape = ShapeN::new([2, 2]);
    let chunk_sums: Vec<([usize; 2], i32)> = arr
        .exact_chunks(&chunk_shape)
        .into_iter_ord(Order::ColMajor)
        .map(|tile| tile.into_iter_unord().fold(0, |a, &x| a + x))
        .indexed()
        .into_iter()
        .collect();
    assert_eq!(
        chunk_sums,
        vec![
            ([0, 0], 1 + 2 + 5 + 6),
            ([1, 0], 9 + 10 + 13 + 14),
            ([0, 1], 3 + 4 + 7 + 8),
            ([1, 1], 11 + 12 + 15 + 16),
        ]
    );

    // 2D windows -> unordered fold + split_at
    let (wl, wr) = arr
        .windows(&chunk_shape)
        .into_iter_unord()
        .axis(0)
        .and_then(|ax| ax.split_at(1))
        .unwrap();
    let count_l = wl.fold(0usize, |c, _w| c + 1);
    let count_r = wr.fold(0usize, |c, _w| c + 1);
    assert_eq!((count_l, count_r), (3, 6));

    // Mutable exact chunks via IntoNdIter: add tile index * 100 to each tile
    arr.exact_chunks_mut(&chunk_shape)
        .into_iter_unord()
        .for_each_indexed(|[tr, tc], tile| {
            let delta = i32::try_from(tr * 2 + tc).unwrap() * 100;
            tile.into_iter_unord().for_each(|x| *x += delta);
        });
    assert_eq!(arr.get(&[0, 0]), Some(&1));
    assert_eq!(arr.get(&[0, 2]), Some(&103));
    assert_eq!(arr.get(&[2, 0]), Some(&209));
    assert_eq!(arr.get(&[2, 2]), Some(&311));

    // Keep ArrayView import exercised
    let _: ArrayView<'_, _, _> = arr.view();
}

#[test]
fn unordered_indexed_tiles_walk_col_major_outer_order() {
    let tile_data: Vec<i32> = (1..=16).collect();
    let cm_4x4 = StridedLayoutN::col_major(ShapeN::new([4, 4])).unwrap();
    let cm_arr = ArrayView::try_from_slice(&tile_data, cm_4x4, 0).unwrap();
    let chunk_shape = ShapeN::new([2, 2]);
    let mut tile_coords = Vec::new();
    cm_arr
        .exact_chunks(&chunk_shape)
        .into_iter_unord()
        .for_each_indexed(|&idx, tile| {
            tile_coords.push((idx, *tile.get(&[0, 0]).unwrap()));
        });
    assert_eq!(
        tile_coords,
        vec![([0, 0], 1), ([1, 0], 3), ([0, 1], 9), ([1, 1], 11)]
    );
}

#[test]
fn planned_tiles_and_planned_tiles_mut() {
    // Immutable planned exact_chunks (col-major + dynamic-rank) and windows.
    let data: Vec<i32> = (1..=16).collect();
    let cm = StridedLayoutN::col_major(ShapeN::new([4, 4])).unwrap();
    let view = ArrayView::try_from_slice(&data, cm, 0).unwrap();
    let chunk = ShapeN::new([2, 2]);
    let planned = view.exact_chunks(&chunk).plan();

    let planned_sum = (&planned)
        .into_iter_unord()
        .fold(0, |acc, t| acc + t.into_iter_unord().fold(0, |a, &x| a + x));
    assert_eq!(planned_sum, (1..=16).sum::<i32>());

    let mut ord_origins = Vec::new();
    for t in (&planned).into_iter_ord(Order::RowMajor) {
        ord_origins.push(*t.get(&[0, 0]).unwrap());
    }
    assert_eq!(ord_origins, vec![1, 9, 3, 11]);

    // Dynamic-rank planned exact_chunks.
    let dyn_layout = nd_strided::StridedLayoutDyn::try_new(
        nd_layout::ShapeDyn::new(&[4, 4]),
        nd_strided::StridesDyn::new(&[4, 1]),
    )
    .unwrap();
    let dyn_view = ArrayView::try_from_slice(&data, dyn_layout, 0).unwrap();
    let dyn_chunk = nd_layout::ShapeDyn::new(&[2, 2]);
    let dyn_planned = dyn_view.exact_chunks(&dyn_chunk).plan();
    let dyn_sum = (&dyn_planned)
        .into_iter_unord()
        .fold(0, |acc, t| acc + t.into_iter_unord().fold(0, |a, &x| a + x));
    assert_eq!(dyn_sum, (1..=16).sum::<i32>());

    // Planned windows.
    let win = ShapeN::new([2, 2]);
    let win_planned = view.windows(&win).plan();
    let win_count = (&win_planned).into_iter_unord().fold(0_usize, |acc, t| {
        acc + t.into_iter_unord().fold(0, |a, _| a + 1)
    });
    assert_eq!(win_count, 9 * 4);

    // Mutable planned exact_chunks.
    let mut mut_data: Vec<i32> = (1..=16).collect();
    let mut mut_view = ArrayViewMut::try_from_slice(&mut mut_data, cm, 0).unwrap();
    let mut planned_mut = mut_view.exact_chunks_mut(&chunk).plan();
    (&mut planned_mut).into_iter_unord().for_each(|t| {
        t.into_iter_unord().for_each(|x| *x *= 2);
    });
    let expected: Vec<i32> = (1..=16).map(|x| x * 2).collect();
    assert_eq!(mut_data, expected);
}
