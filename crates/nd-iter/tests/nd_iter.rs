#![cfg(feature = "alloc")]

extern crate alloc;

use alloc::collections::{BTreeMap, BTreeSet};
use core::mem::MaybeUninit;
use core::ops::ControlFlow;

use nd_iter::{CollectError, IntoNdIter, NdIter, OrderedNdIter};
use nd_layout::{Indices, Order, ShapeDyn, ShapeN};

#[test]
fn indices_ord_and_unord_basic() {
    let idx = Indices::new(ShapeN::new([2, 3]));

    let row_major: Vec<[usize; 2]> = (&idx).into_iter_ord(Order::RowMajor).into_iter().collect();
    assert_eq!(
        row_major,
        vec![[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    );

    let col_major: Vec<[usize; 2]> = (&idx).into_iter_ord(Order::ColMajor).into_iter().collect();
    assert_eq!(
        col_major,
        vec![[0, 0], [1, 0], [0, 1], [1, 1], [0, 2], [1, 2]]
    );

    assert_eq!(
        (&idx).into_iter_ord(Order::ColMajor).order(),
        Order::ColMajor
    );

    let unord_set: BTreeSet<[usize; 2]> = idx.into_iter_unord().collect();
    assert_eq!(unord_set.len(), 6);
    assert_eq!(
        unord_set.into_iter().collect::<Vec<_>>(),
        vec![[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2]]
    );
}

#[test]
fn indices_map_indexed_and_collect_flat() {
    let idx = Indices::new(ShapeN::new([2, 3]));

    let flat_row_major = (&idx)
        .into_iter_unord()
        .map(|[r, c]| r * 10 + c)
        .collect_flat::<Vec<_>>(Order::RowMajor);
    assert_eq!(flat_row_major, vec![0, 1, 2, 10, 11, 12]);

    let flat_col_major = (&idx)
        .into_iter_unord()
        .map(|[r, c]| r * 10 + c)
        .collect_flat::<Vec<_>>(Order::ColMajor);
    assert_eq!(flat_col_major, vec![0, 10, 1, 11, 2, 12]);

    let keyed: BTreeMap<[usize; 2], usize> =
        (&idx).into_iter_unord().map(|[r, c]| r * 10 + c).collect();
    assert_eq!(keyed[&[1, 2]], 12);
    assert_eq!(keyed.len(), 6);

    let indexed_cm: Vec<([usize; 2], usize)> = idx
        .into_iter_ord(Order::ColMajor)
        .map(|[r, c]| r + c)
        .indexed()
        .into_iter()
        .collect();
    assert_eq!(
        indexed_cm,
        vec![
            ([0, 0], 0),
            ([1, 0], 1),
            ([0, 1], 1),
            ([1, 1], 2),
            ([0, 2], 2),
            ([1, 2], 3),
        ]
    );
}

#[test]
fn indices_1d_vec_and_slice_sinks() {
    let idx = Indices::new(ShapeN::new([4]));

    let vec_out: Vec<usize> = (&idx).into_iter_unord().map(|[i]| i * 3).collect();
    assert_eq!(vec_out, vec![0, 3, 6, 9]);

    let mut dst = [0usize; 4];
    (&idx)
        .into_iter_unord()
        .map(|[i]| i + 10)
        .try_collect_into(&mut dst[..])
        .unwrap();
    assert_eq!(dst, [10, 11, 12, 13]);

    let mut wrong = [0usize; 3];
    assert_eq!(
        (&idx)
            .into_iter_unord()
            .map(|[i]| i)
            .try_collect_into(&mut wrong[..]),
        Err(CollectError::ShapeMismatch)
    );

    let mut uninit = [const { MaybeUninit::<String>::uninit() }; 4];
    let init = idx
        .into_iter_unord()
        .map(|[i]| format!("v{i}"))
        .try_collect_into_uninit(&mut uninit[..])
        .unwrap();
    assert_eq!(init, &["v0", "v1", "v2", "v3"]);
    for slot in &mut uninit {
        unsafe { slot.assume_init_drop() };
    }
}

#[test]
fn indices_split_and_try_fold_short_circuit() {
    let idx = Indices::new(ShapeN::new([2, 4]));
    let (left, right) = (&idx)
        .into_iter_ord(Order::RowMajor)
        .map(|[r, c]| r * 10 + c)
        .axis(1)
        .and_then(|ax| ax.split_at(2))
        .unwrap();

    let left_vals: Vec<_> = left.into_iter().collect();
    let right_vals: Vec<_> = right.into_iter().collect();
    assert_eq!(left_vals, vec![0, 1, 10, 11]);
    assert_eq!(right_vals, vec![2, 3, 12, 13]);

    let res = idx
        .into_iter_ord(Order::RowMajor)
        .try_fold(0usize, |acc, [r, c]| {
            if r == 1 && c == 1 {
                ControlFlow::Break(acc)
            } else {
                ControlFlow::Continue(acc + 1)
            }
        });
    assert_eq!(res, ControlFlow::Break(5));
}

#[test]
fn indices_dyn_shape() {
    let idx = Indices::new(ShapeDyn::new(&[2, 3]));
    let flat: Vec<_> = idx
        .into_iter_unord()
        .map(|c| c[0] * 10 + c[1])
        .collect_flat(Order::ColMajor);
    assert_eq!(flat, vec![0, 10, 1, 11, 2, 12]);
}

#[test]
fn indices_flat_sinks_and_generic_collect_flat() {
    let idx = Indices::new(ShapeN::new([2, 3]));
    let boxed: Box<[usize]> = (&idx)
        .into_iter_unord()
        .map(|[r, c]| r * 10 + c)
        .collect_flat(Order::ColMajor);
    assert_eq!(&*boxed, &[0, 10, 1, 11, 2, 12]);

    let mut dst = [0_usize; 6];
    (&idx)
        .into_iter_unord()
        .map(|[r, c]| r * 10 + c)
        .try_collect_flat_into(&mut dst, Order::RowMajor)
        .unwrap();
    assert_eq!(dst, [0, 1, 2, 10, 11, 12]);

    let mut uninit = [MaybeUninit::<usize>::uninit(); 6];
    let init = idx
        .into_iter_unord()
        .map(|[r, c]| r * 10 + c)
        .try_collect_flat_into_uninit(&mut uninit, Order::ColMajor)
        .unwrap();
    assert_eq!(init, &[0, 10, 1, 11, 2, 12]);
}
