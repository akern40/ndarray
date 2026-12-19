use nd_core::{Array, ArrayView};
use nd_iter::{IntoNdIter, NdIter, OrderedNdIter};
use nd_layout::{Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_strided::StridedLayoutN;

fn make_2d(data: Vec<i32>, shape: [usize; 2]) -> Array<OwnedBuf<i32>, StridedLayoutN<2>> {
    let layout = StridedLayoutN::row_major(ShapeN::new(shape)).unwrap();
    Array::try_new(OwnedBuf::from_vec(data), layout, 0).unwrap()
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
fn array_mut_ord_and_unord() {
    let mut arr = make_2d(vec![1, 2, 3, 4], [2, 2]);
    (&mut *arr).into_iter_unord().for_each(|x| *x *= 10);
    assert_eq!(
        arr.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![10, 20, 30, 40]
    );

    let mut visited = Vec::new();
    arr.view_mut()
        .into_iter_ord(Order::ColMajor)
        .for_each_indexed(|&idx, x| {
            *x += 1;
            visited.push((idx, *x));
        });
    assert_eq!(
        visited,
        vec![([0, 0], 11), ([1, 0], 31), ([0, 1], 21), ([1, 1], 41)]
    );
}
