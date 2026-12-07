extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use hegel::{TestCase, generators as gs};
use nd_core::{
    Array, ArrayView, ArrayViewMut, AxisChunksIter, AxisChunksIterMut, AxisIter, AxisIterMut,
    OffsetIterMut, TileIter, TileIterMut, WindowsMut,
};
use nd_layout::{IndexSpace, InvertAxis, LaneLayout, Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_storage::PtrCursor;
use nd_strided::{StridedLayout, StridedLayoutN, StridesN};

const fn assert_send<T: Send>() {}
const fn assert_sync<T: Sync>() {}

#[test]
fn iter_mut_updates_unique_layout_and_rejects_aliased_layout() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let mut data = [1_i32, 2, 3, 4, 5, 6];
    let mut view = ArrayViewMut::try_from_slice(&mut data, layout, 0).unwrap();

    for value in view.try_iter_mut().unwrap() {
        *value *= 10;
    }
    assert_eq!(data, [10, 20, 30, 40, 50, 60]);

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut aliased_view = ArrayViewMut::try_from_slice(&mut data, aliased, 0).unwrap();
    assert!(aliased_view.try_iter_mut().is_none());

    assert_send::<OffsetIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_sync::<OffsetIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
}

#[test]
fn axis_iter_and_axis_iter_mut_cover_rows_and_cols_both_directions() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let mut array = Array::try_new(OwnedBuf::from(vec![1_i32, 2, 3, 4, 5, 6]), layout, 0).unwrap();

    let rows: Vec<Vec<i32>> = array
        .axis(0)
        .unwrap()
        .iter()
        .map(|row| row.iter().copied().collect())
        .collect();
    assert_eq!(rows, vec![vec![1, 2, 3], vec![4, 5, 6]]);

    let rev_cols: Vec<Vec<i32>> = array
        .axis(1)
        .unwrap()
        .iter()
        .rev()
        .map(|col| col.iter().copied().collect())
        .collect();
    assert_eq!(rev_cols, vec![vec![3, 6], vec![2, 5], vec![1, 4]]);
    assert!(array.axis(2).is_none());

    for (row_idx, mut row) in array.axis_mut(0).unwrap().try_iter().unwrap().enumerate() {
        let delta = i32::try_from(row_idx + 1).unwrap() * 100;
        for elem in row.try_iter_mut().unwrap() {
            *elem += delta;
        }
    }
    assert_eq!(
        array.iter().copied().collect::<Vec<_>>(),
        vec![101, 102, 103, 204, 205, 206]
    );

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut buf = [1_i32, 2, 3];
    let mut aliased_view = ArrayViewMut::try_from_slice(&mut buf, aliased, 0).unwrap();
    assert!(aliased_view.axis_mut(0).unwrap().try_iter().is_none());

    assert_send::<AxisIter<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_sync::<AxisIter<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_send::<AxisIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_sync::<AxisIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
}

#[test]
fn lanes_and_lanes_mut_work_with_negative_strides_and_reject_aliasing() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let (rev_layout, delta) = layout.invert_axis(1).unwrap();
    let zero = usize::try_from(delta).unwrap();
    let mut data = [1_i32, 2, 3, 4, 5, 6];

    let view = ArrayView::try_from_slice(&data, rev_layout, zero).unwrap();
    let lanes_axis1: Vec<Vec<i32>> = view
        .axis(1)
        .unwrap()
        .lanes()
        .unwrap()
        .into_iter()
        .map(|lane| lane.iter().copied().collect())
        .collect();
    assert_eq!(lanes_axis1, vec![vec![3, 2, 1], vec![6, 5, 4]]);

    let lanes_axis0: Vec<Vec<i32>> = view
        .axis(0)
        .unwrap()
        .lanes()
        .unwrap()
        .into_iter()
        .map(|lane| lane.iter().copied().collect())
        .collect();
    assert_eq!(lanes_axis0, vec![vec![3, 6], vec![2, 5], vec![1, 4]]);
    assert!(view.axis(2).is_none());

    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, rev_layout, zero).unwrap();
    for (idx, mut lane) in view_mut
        .axis_mut(1)
        .unwrap()
        .lanes()
        .unwrap()
        .into_iter()
        .enumerate()
    {
        let scale = i32::try_from(idx + 1).unwrap() * 10;
        for elem in lane.try_iter_mut().unwrap() {
            *elem *= scale;
        }
    }
    assert_eq!(data, [10, 20, 30, 80, 100, 120]);

    let aliased = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])).unwrap();
    let mut aliased_buf = [1_i32, 2, 3];
    let mut aliased_view = ArrayViewMut::try_from_slice(&mut aliased_buf, aliased, 0).unwrap();
    assert!(aliased_view.axis_mut(1).unwrap().lanes().is_none());

    assert_send::<nd_core::Tiles<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_sync::<nd_core::Tiles<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_send::<nd_core::TilesMut<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_sync::<nd_core::TilesMut<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_send::<TileIter<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_sync::<TileIter<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_send::<TileIterMut<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
    assert_sync::<TileIterMut<'_, PtrCursor<i32>, StridedLayoutN<1>, LaneLayout>>();
}

#[hegel::test]
fn axis_iter_lanes_and_iter_mut_fold_match_elements_across_orders(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d2: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let col_major: bool = tc.draw(gs::booleans());
    let invert_axis: usize = tc.draw(gs::integers().min_value(0).max_value(2));
    let do_invert: bool = tc.draw(gs::booleans());
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(2));

    let order = if col_major {
        Order::ColMajor
    } else {
        Order::RowMajor
    };
    let base = StridedLayoutN::contiguous(ShapeN::new([d0, d1, d2]), order).unwrap();
    let (layout, zero) = if do_invert {
        let (inv, delta) = base.invert_axis(invert_axis).unwrap();
        (inv, usize::try_from(delta).unwrap())
    } else {
        (base, 0)
    };

    let n = d0 * d1 * d2;
    let mut data: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap_or(0) + 1).collect();
    let expected_sum: i32 = data.iter().copied().sum();

    let view = ArrayView::try_from_slice(&data, layout, zero).unwrap();
    let lane_sum = view
        .axis(axis)
        .unwrap()
        .lanes()
        .unwrap()
        .into_iter()
        .fold(0_i32, |acc, lane| acc + lane.fold(0_i32, |s, &x| s + x));
    let axis_sum = view
        .axis(axis)
        .unwrap()
        .iter()
        .fold(0_i32, |acc, sub| acc + sub.fold(0_i32, |s, &x| s + x));
    assert_eq!(lane_sum, expected_sum);
    assert_eq!(axis_sum, expected_sum);

    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, layout, zero).unwrap();
    view_mut
        .axis_mut(axis)
        .unwrap()
        .lanes()
        .unwrap()
        .into_iter()
        .fold((), |(), mut lane| {
            for elem in lane.try_iter_mut().unwrap() {
                *elem += 1;
            }
        });
    let expected_after = expected_sum + i32::try_from(n).unwrap();
    assert_eq!(data.iter().copied().sum::<i32>(), expected_after);
}

#[test]
fn exact_chunks_windows_and_axis_chunks_iter_and_mut() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([4, 5]), Order::RowMajor).unwrap();
    let mut data: Vec<i32> = (0..20).collect();
    let mut array = Array::try_new(OwnedBuf::from(data.clone()), layout, 0).unwrap();

    let chunk_sums: Vec<i32> = array
        .exact_chunks(&ShapeN::new([2, 2]))
        .unwrap()
        .into_iter()
        .map(|chunk| chunk.iter().copied().sum())
        .collect();
    assert_eq!(chunk_sums, vec![12, 20, 52, 60]);

    for (idx, mut chunk) in array
        .exact_chunks_mut(&ShapeN::new([2, 2]))
        .unwrap()
        .into_iter()
        .enumerate()
    {
        let tag = i32::try_from(idx + 1).unwrap() * 100;
        for elem in chunk.try_iter_mut().unwrap() {
            *elem += tag;
        }
    }
    assert_eq!(array.get(&[0, 0]), Some(&100));
    assert_eq!(array.get(&[0, 2]), Some(&202));
    assert_eq!(array.get(&[0, 4]), Some(&4));
    assert_eq!(array.get(&[2, 0]), Some(&310));
    assert_eq!(array.get(&[2, 2]), Some(&412));

    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();
    let window_count = view
        .windows(&ShapeN::new([2, 3]))
        .unwrap()
        .into_iter()
        .count();
    assert_eq!(window_count, 9);

    let chunk_lens: Vec<usize> = view
        .axis(1)
        .unwrap()
        .chunks(2)
        .unwrap()
        .rev()
        .map(|chunk| chunk.shape().as_array()[1])
        .collect();
    assert_eq!(chunk_lens, vec![1, 2, 2]);

    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, layout, 0).unwrap();
    let mut windows_mut = view_mut.windows_mut(&ShapeN::new([2, 2])).unwrap();
    assert_eq!(windows_mut.remaining(), Some(12));
    windows_mut.for_each(|mut win| {
        if let Some(cell) = win.get_mut(&[0, 0]) {
            *cell += 1;
        }
    });
    assert_eq!(windows_mut.remaining(), Some(0));
    assert_eq!(data[0], 1);
    assert_eq!(data[19], 19);

    let mut view_mut2 = ArrayViewMut::try_from_slice(&mut data, layout, 0).unwrap();
    for (idx, mut chunk) in view_mut2
        .axis_mut(0)
        .unwrap()
        .chunks(3)
        .unwrap()
        .enumerate()
    {
        let delta = i32::try_from(idx + 1).unwrap() * 1000;
        for elem in chunk.try_iter_mut().unwrap() {
            *elem += delta;
        }
    }
    assert_eq!(data[0], 1001);
    assert_eq!(data[15], 2015);

    assert_send::<WindowsMut<'_, PtrCursor<i32>, StridedLayoutN<2>, StridedLayoutN<2>>>();
    assert_sync::<WindowsMut<'_, PtrCursor<i32>, StridedLayoutN<2>, StridedLayoutN<2>>>();
    assert_send::<AxisChunksIter<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_sync::<AxisChunksIter<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_send::<AxisChunksIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
    assert_sync::<AxisChunksIterMut<'_, PtrCursor<i32>, StridedLayoutN<2>>>();
}

#[hegel::test]
fn chunks_windows_and_axis_chunks_fold_match_elements(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let d1: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let c0: usize = tc.draw(gs::integers().min_value(1).max_value(3));
    let c1: usize = tc.draw(gs::integers().min_value(1).max_value(3));
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(1));
    let col_major: bool = tc.draw(gs::booleans());
    let do_invert: bool = tc.draw(gs::booleans());

    let order = if col_major {
        Order::ColMajor
    } else {
        Order::RowMajor
    };
    let base = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), order).unwrap();
    let (layout, zero) = if do_invert {
        let (inv, delta) = base.invert_axis(axis).unwrap();
        (inv, usize::try_from(delta).unwrap())
    } else {
        (base, 0)
    };

    let n = d0 * d1;
    let mut data: Vec<i32> = (0..n).map(|i| i32::try_from(i).unwrap_or(0) + 1).collect();
    let total_sum: i32 = data.iter().copied().sum();

    let view = ArrayView::try_from_slice(&data, layout, zero).unwrap();
    let axis_chunks_sum = view
        .axis(axis)
        .unwrap()
        .chunks(c0)
        .unwrap()
        .fold(0_i32, |acc, chunk| acc + chunk.fold(0_i32, |s, &x| s + x));
    assert_eq!(axis_chunks_sum, total_sum);

    let exact_chunks_count = view
        .exact_chunks(&ShapeN::new([c0, c1]))
        .unwrap()
        .into_iter()
        .count();
    assert_eq!(exact_chunks_count, (d0 / c0) * (d1 / c1));

    let expected_windows = if d0 >= c0 && d1 >= c1 {
        (d0 - c0 + 1) * (d1 - c1 + 1)
    } else {
        0
    };
    let windows_count = view
        .windows(&ShapeN::new([c0, c1]))
        .unwrap()
        .into_iter()
        .count();
    assert_eq!(windows_count, expected_windows);

    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, layout, zero).unwrap();
    let mut visited = 0_usize;
    view_mut
        .windows_mut(&ShapeN::new([c0, c1]))
        .unwrap()
        .for_each(|mut win| {
            visited += 1;
            if let Some(cell) = win.get_mut(&[0, 0]) {
                *cell += 1;
            }
        });
    assert_eq!(visited, expected_windows);
    assert_eq!(
        data.iter().copied().sum::<i32>(),
        total_sum + i32::try_from(expected_windows).unwrap()
    );
}

#[test]
fn axis_windows_and_stepped_windows_cover_expected_tiles() {
    let layout = StridedLayoutN::contiguous(ShapeN::new([4, 5]), Order::RowMajor).unwrap();
    let mut data: Vec<i32> = (0..20).collect();
    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();

    let axis_wins: Vec<Vec<i32>> = view
        .axis(0)
        .unwrap()
        .windows(2)
        .unwrap()
        .step(&[2])
        .unwrap()
        .into_iter()
        .map(|w| w.iter().copied().collect())
        .collect();
    assert_eq!(
        axis_wins,
        vec![
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            vec![10, 11, 12, 13, 14, 15, 16, 17, 18, 19],
        ]
    );

    let rev_axis_wins: Vec<i32> = view
        .axis(1)
        .unwrap()
        .windows(2)
        .unwrap()
        .step_axis(0, -2)
        .unwrap()
        .into_iter()
        .map(|w| *w.get(&[0, 0]).unwrap())
        .collect();
    assert_eq!(rev_axis_wins, vec![3, 1]);

    let stepped_2d: Vec<i32> = view
        .windows(&ShapeN::new([2, 2]))
        .unwrap()
        .step(&[2, 2])
        .unwrap()
        .into_iter()
        .map(|w| *w.get(&[0, 0]).unwrap())
        .collect();
    assert_eq!(stepped_2d, vec![0, 2, 10, 12]);
    assert!(
        view.windows(&ShapeN::new([2, 2]))
            .unwrap()
            .step(&[0, 1])
            .is_none()
    );
    assert!(
        view.windows(&ShapeN::new([2, 2]))
            .unwrap()
            .step(&[1])
            .is_none()
    );

    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, layout, 0).unwrap();
    view_mut
        .axis_mut(0)
        .unwrap()
        .windows(2)
        .unwrap()
        .step(&[2])
        .unwrap()
        .for_each(|mut w| {
            if let Some(cell) = w.get_mut(&[0, 0]) {
                *cell += 100;
            }
        });
    assert_eq!(data[0], 100);
    assert_eq!(data[5], 5);
    assert_eq!(data[10], 110);
}

#[hegel::test]
fn axis_windows_and_step_fold_match_iter(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let d1: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let win: usize = tc.draw(gs::integers().min_value(1).max_value(5));
    let step: isize = tc.draw(gs::integers().min_value(1).max_value(3));
    let neg_step: bool = tc.draw(gs::booleans());
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(1));
    let col_major: bool = tc.draw(gs::booleans());

    let order = if col_major {
        Order::ColMajor
    } else {
        Order::RowMajor
    };
    let layout = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), order).unwrap();
    let data: Vec<i32> = (0..(d0 * d1))
        .map(|i| i32::try_from(i).unwrap_or(0) + 1)
        .collect();
    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();
    let signed_step = if neg_step { -step } else { step };

    let via_iter: Vec<i32> = view
        .axis(axis)
        .unwrap()
        .windows(win)
        .unwrap()
        .step_axis(0, signed_step)
        .unwrap()
        .into_iter()
        .map(|w| w.iter().copied().sum())
        .collect();
    let via_fold = view
        .axis(axis)
        .unwrap()
        .windows(win)
        .unwrap()
        .step_axis(0, signed_step)
        .unwrap()
        .into_iter()
        .fold(Vec::new(), |mut acc, w| {
            acc.push(w.fold(0_i32, |s, &x| s + x));
            acc
        });
    assert_eq!(via_iter, via_fold);

    let axis_len = if axis == 0 { d0 } else { d1 };
    let expected_unstepped = if win <= axis_len {
        axis_len - win + 1
    } else {
        0
    };
    let expected_count = if expected_unstepped == 0 {
        0
    } else {
        expected_unstepped.div_ceil(step.unsigned_abs())
    };
    assert_eq!(via_iter.len(), expected_count);
}

#[test]
fn indexed_adapter_works_on_iter_iter_mut_and_tile_iters() {
    use nd_layout::ShapeDyn;
    use nd_strided::StridedLayoutDyn;

    let data: Vec<i32> = (0..12).collect();
    let layout = StridedLayoutN::contiguous(ShapeN::new([3, 4]), Order::RowMajor).unwrap();
    let view = ArrayView::try_from_slice(&data, layout, 0).unwrap();

    let via_next: Vec<([usize; 2], i32)> = view.indexed_iter().map(|(idx, &v)| (idx, v)).collect();
    let via_fold = view.indexed_iter().fold(Vec::new(), |mut acc, (idx, &v)| {
        acc.push((idx, v));
        acc
    });
    assert_eq!(via_next, via_fold);
    for (idx, v) in &via_next {
        assert_eq!(view.get(idx), Some(v));
    }

    let win_indexed: Vec<([usize; 2], i32)> = view
        .windows(&ShapeN::new([2, 2]))
        .unwrap()
        .indexed()
        .map(|(idx, w)| (idx, *w.get(&[0, 0]).unwrap()))
        .collect();
    assert_eq!(
        win_indexed,
        vec![
            ([0, 0], 0),
            ([0, 1], 1),
            ([0, 2], 2),
            ([1, 0], 4),
            ([1, 1], 5),
            ([1, 2], 6),
        ]
    );

    let lane_indexed: Vec<([usize; 1], Vec<i32>)> = view
        .axis(1)
        .unwrap()
        .lanes()
        .unwrap()
        .indexed()
        .map(|(idx, lane)| (idx, lane.iter().copied().collect()))
        .collect();
    assert_eq!(
        lane_indexed,
        vec![
            ([0], vec![0, 1, 2, 3]),
            ([1], vec![4, 5, 6, 7]),
            ([2], vec![8, 9, 10, 11]),
        ]
    );

    let axis_win_indexed: Vec<([usize; 1], i32)> = view
        .axis(0)
        .unwrap()
        .windows(2)
        .unwrap()
        .indexed()
        .map(|(idx, w)| (idx, *w.get(&[0, 0]).unwrap()))
        .collect();
    assert_eq!(axis_win_indexed, vec![([0], 0), ([1], 4)]);

    let dyn_layout =
        StridedLayoutDyn::contiguous(ShapeDyn::from(vec![3, 4]), Order::RowMajor).unwrap();
    let dyn_view = ArrayView::try_from_slice(&data, dyn_layout, 0).unwrap();
    let dyn_indexed: Vec<(Vec<usize>, i32)> =
        dyn_view.indexed_iter().map(|(idx, &v)| (idx, v)).collect();
    assert_eq!(dyn_indexed.len(), 12);
    assert_eq!(dyn_indexed[5], (vec![1, 1], 5));
}

#[test]
fn indexed_adapter_works_on_mut_iter_and_mut_tile_iters() {
    let mut data: Vec<i32> = (0..12).collect();
    let layout = StridedLayoutN::contiguous(ShapeN::new([3, 4]), Order::RowMajor).unwrap();
    let mut view_mut = ArrayViewMut::try_from_slice(&mut data, layout, 0).unwrap();
    view_mut
        .try_indexed_iter_mut()
        .unwrap()
        .for_each(|([r, c], cell)| {
            *cell = i32::try_from(r * 100 + c).unwrap_or(0);
        });
    assert_eq!(view_mut.get(&[0, 0]), Some(&0));
    assert_eq!(view_mut.get(&[1, 1]), Some(&101));
    assert_eq!(view_mut.get(&[2, 3]), Some(&203));

    view_mut
        .axis_mut(1)
        .unwrap()
        .lanes()
        .unwrap()
        .indexed()
        .for_each(|([row], mut lane)| {
            if let Some(first) = lane.get_mut(&[0]) {
                *first += i32::try_from(row * 1000).unwrap_or(0);
            }
        });
    assert_eq!(data[0], 0);
    assert_eq!(data[4], 1100);
    assert_eq!(data[8], 2200);
}

#[hegel::test]
fn indexed_iter_and_windows_match_direct_coords(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(1).max_value(4));
    let d1: usize = tc.draw(gs::integers().min_value(1).max_value(4));
    let col_major: bool = tc.draw(gs::booleans());
    let invert_0: bool = tc.draw(gs::booleans());

    let order = if col_major {
        Order::ColMajor
    } else {
        Order::RowMajor
    };
    let mut layout = StridedLayoutN::contiguous(ShapeN::new([d0, d1]), order).unwrap();
    let mut origin = 0_usize;
    if invert_0 {
        let (inv, delta) = layout.invert_axis(0).unwrap();
        layout = inv;
        origin = origin.checked_add_signed(delta).unwrap();
    }
    let data: Vec<i32> = (0..(d0 * d1))
        .map(|i| i32::try_from(i).unwrap_or(0))
        .collect();
    let view = ArrayView::try_from_slice(&data, layout, origin).unwrap();

    let via_next: Vec<([usize; 2], i32)> = view.indexed_iter().map(|(idx, &v)| (idx, v)).collect();
    let via_fold = view.indexed_iter().fold(Vec::new(), |mut acc, (idx, &v)| {
        acc.push((idx, v));
        acc
    });
    assert_eq!(via_next, via_fold);
    assert_eq!(via_next.len(), d0 * d1);
    for (idx, v) in via_next {
        assert_eq!(view.get(&idx), Some(&v));
    }
}
