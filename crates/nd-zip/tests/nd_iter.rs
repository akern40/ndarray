use nd_core::Array;
use nd_iter::{IntoNdIter, NdIter, OrderedNdIter};
use nd_layout::{Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_strided::StridedLayoutN;
use nd_zip::Zip;

fn make_2d(data: Vec<i32>, shape: [usize; 2]) -> Array<OwnedBuf<i32>, StridedLayoutN<2>> {
    let Some(layout) = StridedLayoutN::row_major(ShapeN::new(shape)) else {
        unreachable!()
    };
    Array::try_new(OwnedBuf::from_vec(data), layout, 0).unwrap_or_else(|| unreachable!())
}

#[test]
fn zip_into_nd_iter_ord_unord_and_collect_into() {
    let a = make_2d(vec![1, 2, 3, 4, 5, 6], [2, 3]);
    let b = make_2d(vec![10, 20, 30, 40, 50, 60], [2, 3]);

    // Ordered Zip via IntoNdIter
    let cm: Vec<([usize; 2], i32)> = Zip::from(a.view())
        .and(b.view())
        .into_iter_ord(Order::ColMajor)
        .map(|(&x, &y)| x + y)
        .indexed()
        .into_iter()
        .collect();
    assert_eq!(
        cm,
        vec![
            ([0, 0], 11),
            ([1, 0], 44),
            ([0, 1], 22),
            ([1, 1], 55),
            ([0, 2], 33),
            ([1, 2], 66),
        ]
    );
    assert_eq!(
        Zip::from(a.view())
            .and(b.view())
            .into_iter_ord(Order::RowMajor)
            .order(),
        Order::RowMajor
    );

    // Unordered Zip via IntoNdIter -> fold, collect_flat, and try_collect_into
    let dot = Zip::from(a.view())
        .and(b.view())
        .into_iter_unord()
        .fold(0, |acc, (&x, &y)| acc + x * y);
    assert_eq!(dot, 10 + 40 + 90 + 160 + 250 + 360);

    let row_layout = StridedLayoutN::row_major(ShapeN::new([2, 3])).unwrap();
    let mut flat = vec![0; 6];
    Zip::from(a.view())
        .and(b.view())
        .into_iter_unord()
        .map(|(&x, &y)| x + y)
        .try_scatter_into(&mut flat, &row_layout)
        .unwrap();
    assert_eq!(flat, vec![11, 22, 33, 44, 55, 66]);

    let mut out = make_2d(vec![0; 6], [2, 3]);
    Zip::from(a.view())
        .and(b.view())
        .into_iter_unord()
        .map(|(&x, &y)| x + y)
        .try_collect_into(&mut *out)
        .unwrap();
    assert_eq!(out.owner().as_slice(), &[11, 22, 33, 44, 55, 66]);
}

#[test]
fn zip_split_and_tiles() {
    let a = make_2d((1..=16).collect(), [4, 4]);
    let b = make_2d((101..=116).collect(), [4, 4]);

    let (l, r) = Zip::from(a.view())
        .and(b.view())
        .into_iter_unord()
        .axis(0)
        .and_then(|ax| ax.split_at(2))
        .unwrap();
    let sum_l = l.fold(0, |acc, (&x, &y)| acc + (y - x));
    let sum_r = r.fold(0, |acc, (&x, &y)| acc + (y - x));
    assert_eq!((sum_l, sum_r), (800, 800));

    // Zip over subarray tiles!
    let chunk_shape = ShapeN::new([2, 2]);
    let tile_layout = StridedLayoutN::row_major(ShapeN::new([2, 2])).unwrap();
    let mut tile_diffs = vec![0; 4];
    Zip::from(a.exact_chunks(&chunk_shape))
        .and(b.exact_chunks(&chunk_shape))
        .into_iter_unord()
        .map(|(ta, tb)| {
            Zip::from(ta)
                .and(tb)
                .into_iter_unord()
                .fold(0, |acc, (&x, &y)| acc + (y - x))
        })
        .try_scatter_into(&mut tile_diffs, &tile_layout)
        .unwrap();
    assert_eq!(tile_diffs, vec![400, 400, 400, 400]);
}

#[test]
fn zip_unordered_indexed_walks_col_major_memory_order() {
    let a_data = [1, 2, 3, 4, 5, 6];
    let b_data = [10, 20, 30, 40, 50, 60];
    let cm = StridedLayoutN::col_major(ShapeN::new([3, 2])).unwrap();
    let a = nd_core::ArrayView::try_from_slice(&a_data, cm, 0).unwrap();
    let b = nd_core::ArrayView::try_from_slice(&b_data, cm, 0).unwrap();

    let mut visited = Vec::new();
    Zip::from(a)
        .and(b)
        .into_iter_unord()
        .for_each_indexed(|&idx, (&x, &y)| visited.push((idx, x + y)));

    assert_eq!(
        visited,
        vec![
            ([0, 0], 11),
            ([1, 0], 22),
            ([2, 0], 33),
            ([0, 1], 44),
            ([1, 1], 55),
            ([2, 1], 66),
        ]
    );
}
