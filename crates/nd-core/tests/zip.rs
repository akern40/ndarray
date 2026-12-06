use hegel::{TestCase, generators as gs};
use nd_core::{ArrayBase, Zip2, Zip3};
use nd_layout::{Layout, ShapeDyn, ShapeN};
use nd_strided::{StridedLayout, StridesDyn, StridesN};

fn make_array(
    shape: [usize; 3],
    strides: [isize; 3],
    seed_offset: u64,
) -> (Vec<u64>, StridedLayout<ShapeN<3>, StridesN<3>>, usize) {
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };
    let (origin, data_len) = match layout.offset_bounds() {
        Some((min, max)) => (
            usize::try_from(-min.min(0)).unwrap_or(0),
            usize::try_from(max - min.min(0) + 1).unwrap_or(1),
        ),
        None => (0, 0),
    };
    let data: Vec<u64> = (0..data_len as u64)
        .map(|i| i.wrapping_add(seed_offset))
        .collect();
    (data, layout, origin)
}

#[test]
fn zip_rejects_mismatched_shapes() {
    let d1 = [1_u64, 2, 3, 4, 5, 6];
    let d2 = [10_u64, 20, 30, 40, 50, 60];
    let Some(l1) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(l2) = StridedLayout::try_new(ShapeN::new([3, 2]), StridesN::new([2, 1])) else {
        unreachable!()
    };
    let Some(a) = ArrayBase::try_compose(d1.as_slice(), l1, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(d2.as_slice(), l2, 0) else {
        unreachable!()
    };

    assert!(Zip2::try_new(&a, &b).is_none());
    assert!(Zip3::try_new(&a, &a, &b).is_none());
    let Some(z2) = Zip2::try_new(&a, &a) else {
        unreachable!()
    };
    assert!(z2.try_and(&b).is_none());
}

#[test]
fn zip_handles_empty_and_rank_zero() {
    let data = [1_u64, 2, 3];
    let Some(empty_l) = StridedLayout::try_new(ShapeN::new([0, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(ea) = ArrayBase::try_compose(data.as_slice(), empty_l, data.len()) else {
        unreachable!()
    };
    let Some(eb) = ArrayBase::try_compose(data.as_slice(), empty_l, data.len()) else {
        unreachable!()
    };
    let Some(z2) = Zip2::try_new(&ea, &eb) else {
        unreachable!()
    };
    assert_eq!(z2.reduce(9_u64, |acc, &x, &y| acc + x + y), 9);
    assert_eq!(z2.fold(9_u64, |acc, &x, &y| acc + x + y), 9);
    assert_eq!(
        z2.map(|&x, &y| x + y).collect::<Vec<_>>(),
        Vec::<u64>::new()
    );

    let Some(z3) = Zip3::try_new(&ea, &eb, &ea) else {
        unreachable!()
    };
    assert_eq!(z3.reduce(11_u64, |acc, &x, &y, &z| acc + x + y + z), 11);
    assert_eq!(
        z3.map(|&x, &y, &z| x + y + z).collect::<Vec<_>>(),
        Vec::<u64>::new()
    );

    let r0_a = [7_u64];
    let r0_b = [5_u64];
    let r0_c = [3_u64];
    let Some(r0_l) = StridedLayout::try_new(ShapeN::<0>::new([]), StridesN::<0>::new([])) else {
        unreachable!()
    };
    let Some(a0) = ArrayBase::try_compose(r0_a.as_slice(), r0_l, 0) else {
        unreachable!()
    };
    let Some(b0) = ArrayBase::try_compose(r0_b.as_slice(), r0_l, 0) else {
        unreachable!()
    };
    let Some(c0) = ArrayBase::try_compose(r0_c.as_slice(), r0_l, 0) else {
        unreachable!()
    };
    let Some(zr2) = Zip2::try_new(&a0, &b0) else {
        unreachable!()
    };
    assert_eq!(zr2.reduce(0, |acc, &x, &y| acc + x * y), 35);
    assert_eq!(zr2.map(|&x, &y| x + y).collect::<Vec<_>>(), vec![12]);

    let Some(zr3) = Zip3::try_new(&a0, &b0, &c0) else {
        unreachable!()
    };
    assert_eq!(zr3.reduce(0, |acc, &x, &y, &z| acc + x * y + z), 38);
    assert_eq!(
        zr3.map(|&x, &y, &z| x * y + z).collect::<Vec<_>>(),
        vec![38]
    );
}

#[test]
fn zip_handles_mismatched_orders_negative_and_broadcast_strides() {
    let d_a: Vec<u64> = (1..=12).collect();
    let d_b: Vec<u64> = (100..112).collect();
    let d_c: Vec<u64> = vec![2, 3, 5, 7];

    let Some(l_a) = StridedLayout::try_new(ShapeN::new([3, 4]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(l_b) = StridedLayout::try_new(ShapeN::new([3, 4]), StridesN::new([-1, -3])) else {
        unreachable!()
    };
    let Some(l_c) = StridedLayout::try_new(ShapeN::new([3, 4]), StridesN::new([0, 1])) else {
        unreachable!()
    };

    let Some(a) = ArrayBase::try_compose(d_a.as_slice(), l_a, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(d_b.as_slice(), l_b, 11) else {
        unreachable!()
    };
    let Some(c) = ArrayBase::try_compose(d_c.as_slice(), l_c, 0) else {
        unreachable!()
    };

    let expected_ab: Vec<u64> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
    let expected_abc: Vec<u64> = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((&x, &y), &z)| x * y + z)
        .collect();

    let Some(z2) = Zip2::try_new(&a, &b) else {
        unreachable!()
    };
    assert_eq!(
        z2.reduce(0_u64, |acc, &x, &y| acc + x * y),
        expected_ab.iter().copied().sum::<u64>()
    );
    assert_eq!(
        z2.fold(Vec::new(), |mut acc, &x, &y| {
            acc.push(x * y);
            acc
        }),
        expected_ab
    );
    let Some(z2_collect) = Zip2::try_new(&a, &b) else {
        unreachable!()
    };
    assert_eq!(
        z2_collect.map(|&x, &y| x * y).collect::<Vec<_>>(),
        expected_ab
    );

    let Some(z3) = z2.try_and(&c) else {
        unreachable!()
    };
    assert_eq!(
        z3.reduce(0_u64, |acc, &x, &y, &z| acc + x * y + z),
        expected_abc.iter().copied().sum::<u64>()
    );
    assert_eq!(
        z3.map(|&x, &y, &z| x * y + z).collect::<Vec<_>>(),
        expected_abc
    );
}

#[test]
fn zip_handles_dynamic_rank_above_twelve() {
    let shape = ShapeDyn::new(&[2; 14]);
    let s1 = StridesDyn::new(&[0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
    let s2 = StridesDyn::new(&[1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]);
    let Some(l1) = StridedLayout::try_new(shape.clone(), s1) else {
        unreachable!()
    };
    let Some(l2) = StridedLayout::try_new(shape, s2) else {
        unreachable!()
    };
    let d1: Vec<u64> = (1..=8).collect();
    let d2: Vec<u64> = (10..=17).collect();
    let Some(a) = ArrayBase::try_compose(d1.as_slice(), l1, 0) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(d2.as_slice(), l2, 0) else {
        unreachable!()
    };

    let expected: Vec<u64> = a.iter().zip(b.iter()).map(|(&x, &y)| x * y).collect();
    let Some(z2) = Zip2::try_new(&a, &b) else {
        unreachable!()
    };
    assert_eq!(
        z2.reduce(0_u64, |acc, &x, &y| acc + x * y),
        expected.iter().copied().sum::<u64>()
    );
    assert_eq!(z2.map(|&x, &y| x * y).collect::<Vec<_>>(), expected);
}

#[hegel::test]
fn zip2_matches_offset_iter_3d(tc: TestCase) {
    let shape: [usize; 3] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(0).max_value(3),
    ));
    let strides_a: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let strides_b: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));

    let (da, la, oa) = make_array(shape, strides_a, 1);
    let (db, lb, ob) = make_array(shape, strides_b, 100);
    let Some(a) = ArrayBase::try_compose(da.as_slice(), la, oa) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), lb, ob) else {
        unreachable!()
    };

    let expected_pairs: Vec<(u64, u64)> = a.iter().zip(b.iter()).map(|(&x, &y)| (x, y)).collect();
    let mut expected_sorted = expected_pairs.clone();
    expected_sorted.sort_unstable();
    let expected_dot: u64 = expected_pairs.iter().map(|&(x, y)| x.wrapping_mul(y)).sum();

    let Some(z) = Zip2::try_new(&a, &b) else {
        unreachable!()
    };
    let mut visited = Vec::new();
    z.for_each(|&x, &y| visited.push((x, y)));
    visited.sort_unstable();
    assert_eq!(visited, expected_sorted);

    assert_eq!(
        z.reduce(0_u64, |acc, &x, &y| acc.wrapping_add(x.wrapping_mul(y))),
        expected_dot
    );

    let folded = z.fold(Vec::new(), |mut acc, &x, &y| {
        acc.push((x, y));
        acc
    });
    assert_eq!(folded, expected_pairs);

    let collected = z.map(|&x, &y| (x, y)).collect::<Vec<_>>();
    assert_eq!(collected, expected_pairs);
}

#[hegel::test]
fn zip3_matches_offset_iter_3d(tc: TestCase) {
    let shape: [usize; 3] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(0).max_value(3),
    ));
    let strides_a: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-2).max_value(2),
    ));
    let strides_b: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-2).max_value(2),
    ));
    let strides_c: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-2).max_value(2),
    ));

    let (da, la, oa) = make_array(shape, strides_a, 1);
    let (db, lb, ob) = make_array(shape, strides_b, 50);
    let (dc, lc, oc) = make_array(shape, strides_c, 200);
    let Some(a) = ArrayBase::try_compose(da.as_slice(), la, oa) else {
        unreachable!()
    };
    let Some(b) = ArrayBase::try_compose(db.as_slice(), lb, ob) else {
        unreachable!()
    };
    let Some(c) = ArrayBase::try_compose(dc.as_slice(), lc, oc) else {
        unreachable!()
    };

    let expected: Vec<u64> = a
        .iter()
        .zip(b.iter())
        .zip(c.iter())
        .map(|((&x, &y), &z)| x.wrapping_mul(y).wrapping_add(z))
        .collect();
    let expected_sum: u64 = expected.iter().copied().fold(0, u64::wrapping_add);

    let Some(z) = Zip3::try_new(&a, &b, &c) else {
        unreachable!()
    };
    assert_eq!(
        z.reduce(0_u64, |acc, &x, &y, &z| {
            acc.wrapping_add(x.wrapping_mul(y).wrapping_add(z))
        }),
        expected_sum
    );
    assert_eq!(
        z.fold(Vec::new(), |mut acc, &x, &y, &z| {
            acc.push(x.wrapping_mul(y).wrapping_add(z));
            acc
        }),
        expected
    );
    assert_eq!(
        z.map(|&x, &y, &z| x.wrapping_mul(y).wrapping_add(z))
            .collect::<Vec<_>>(),
        expected
    );
}
