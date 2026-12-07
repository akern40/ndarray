extern crate alloc;

use alloc::vec;
use alloc::vec::Vec;

use hegel::{TestCase, generators as gs};
use nd_layout::{Indices, ShapeDyn, ShapeN};

#[test]
fn indices_handles_rank_0_empty_fixed_and_dynamic() {
    let mut r0 = Indices::new(ShapeN::new([])).into_iter();
    assert_eq!(r0.size_hint(), (1, Some(1)));
    assert_eq!(r0.next(), Some([]));
    assert_eq!(r0.next(), None);
    assert_eq!(r0.next(), None);
    assert_eq!(
        Indices::new(ShapeN::new([]))
            .into_iter()
            .fold(0_usize, |acc, _| acc + 1),
        1
    );

    let mut empty = Indices::new(ShapeN::new([2, 0, 4])).into_iter();
    assert_eq!(empty.size_hint(), (0, Some(0)));
    assert_eq!(empty.next(), None);
    assert_eq!(
        Indices::new(ShapeN::new([2, 0, 4]))
            .into_iter()
            .fold(0_usize, |acc, _| acc + 1),
        0
    );

    let r12 = ShapeN::new([1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2]);
    let collected_r12: Vec<[usize; 12]> = Indices::new(r12).into_iter().collect();
    assert_eq!(collected_r12.len(), 4);
    assert_eq!(collected_r12[0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(collected_r12[1], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    assert_eq!(collected_r12[2], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(collected_r12[3], [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]);

    let dyn_r0: Vec<Vec<usize>> = Indices::new(ShapeDyn::from(vec![])).into_iter().collect();
    assert_eq!(dyn_r0, vec![Vec::<usize>::new()]);

    let dyn_empty: Vec<Vec<usize>> = Indices::new(ShapeDyn::from(vec![3, 0]))
        .into_iter()
        .collect();
    assert_eq!(dyn_empty, Vec::<Vec<usize>>::new());

    let dyn_2d: Vec<Vec<usize>> = Indices::new(ShapeDyn::from(vec![2, 3]))
        .into_iter()
        .collect();
    assert_eq!(
        dyn_2d,
        vec![
            vec![0, 0],
            vec![0, 1],
            vec![0, 2],
            vec![1, 0],
            vec![1, 1],
            vec![1, 2],
        ]
    );

    let shape = ShapeN::new([2, 3]);
    assert!(Indices::new(shape).split_at(2, 0).is_none());
    assert!(Indices::new(shape).split_at(0, 3).is_none());
}

#[hegel::test]
fn indices_next_fold_and_split_match_row_major_coords(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let d2: usize = tc.draw(gs::integers().min_value(0).max_value(4));
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(2));
    let dims = [d0, d1, d2];
    let split: usize = tc.draw(gs::integers().min_value(0).max_value(dims[axis]));

    let mut expected = Vec::new();
    for i in 0..d0 {
        for j in 0..d1 {
            for k in 0..d2 {
                expected.push([i, j, k]);
            }
        }
    }

    let shape = ShapeN::new(dims);
    let via_next: Vec<[usize; 3]> = Indices::new(shape).into_iter().collect();
    let via_fold: Vec<[usize; 3]> =
        Indices::new(shape)
            .into_iter()
            .fold(Vec::new(), |mut acc, idx| {
                acc.push(idx);
                acc
            });
    assert_eq!(via_next, expected);
    assert_eq!(via_fold, expected);

    let dyn_shape = ShapeDyn::from(dims.to_vec());
    let via_dyn: Vec<Vec<usize>> = Indices::new(dyn_shape.clone()).into_iter().collect();
    let expected_dyn: Vec<Vec<usize>> = expected.iter().map(|c| c.to_vec()).collect();
    assert_eq!(via_dyn, expected_dyn);

    let (left, right) = Indices::new(shape).split_at(axis, split).unwrap();
    let mut combined: Vec<[usize; 3]> = left.into_iter().collect();
    for coord in &combined {
        assert!(coord[axis] < split);
    }
    let right_coords: Vec<[usize; 3]> = right.into_iter().collect();
    for coord in &right_coords {
        assert!(coord[axis] >= split && coord[axis] < dims[axis]);
    }
    combined.extend(right_coords);
    combined.sort_unstable();
    assert_eq!(combined, expected);

    let (dyn_left, dyn_right) = Indices::new(dyn_shape).split_at(axis, split).unwrap();
    let mut dyn_combined: Vec<Vec<usize>> = dyn_left.into_iter().collect();
    dyn_combined.extend(dyn_right);
    dyn_combined.sort_unstable();
    assert_eq!(dyn_combined, expected_dyn);
}
