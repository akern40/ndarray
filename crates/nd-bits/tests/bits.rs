use hegel::{TestCase, generators as gs};
use nd_bits::BitSlice;
use nd_core::ArrayBase;
use nd_layout::{Layout, ShapeN};
use nd_storage::Storage;
use nd_strided::{StridedLayout, StridesN};

#[test]
fn bit_slice_cursor_traversal_and_collect() {
    let words = [0b1011_0010_1101_u64, 0b0101_1001_u64];
    let Some(bits) = BitSlice::from_offset(&words, 3, 72) else {
        unreachable!()
    };
    let Some(layout) = StridedLayout::try_new(ShapeN::new([4, 6]), StridesN::new([8, 2])) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(bits, layout, 0) else {
        unreachable!()
    };

    let expected: Vec<bool> = layout
        .offsets()
        .map(|offset| {
            let Ok(pos) = usize::try_from(offset) else {
                unreachable!()
            };
            let Some(bit) = bits.get(pos) else {
                unreachable!()
            };
            bit
        })
        .collect();
    let expected_ones = expected.iter().filter(|&&b| b).count();

    let mut visited_ones = 0_usize;
    array.for_each(|b| visited_ones += usize::from(b));
    assert_eq!(visited_ones, expected_ones);
    assert_eq!(
        array.reduce(0_usize, |acc, b| acc + usize::from(b)),
        expected_ones
    );
    assert_eq!(
        array.fold(Vec::new(), |mut acc, b| {
            acc.push(b);
            acc
        }),
        expected
    );
    assert_eq!(array.collect::<Vec<_>>(), expected);
    assert_eq!(
        array.map(u8::from).collect::<Vec<_>>(),
        expected.iter().map(|&b| u8::from(b)).collect::<Vec<_>>()
    );
}

#[hegel::test]
fn bit_slice_traversal_matches_direct_lookup_3d(tc: TestCase) {
    let shape: [usize; 3] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(0).max_value(3),
    ));
    let strides: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let bit_offset: usize = tc.draw(gs::integers::<usize>().min_value(0).max_value(63));
    let words: [u64; 3] = tc.draw(gs::arrays(gs::integers::<u64>()));

    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };
    let (origin, bit_len) = match layout.offset_bounds() {
        Some((min, max)) => (
            usize::try_from(-min.min(0)).unwrap_or(0),
            usize::try_from(max - min.min(0) + 1).unwrap_or(1),
        ),
        None => (0, 0),
    };
    let Some(bits) = BitSlice::from_offset(&words, bit_offset, bit_len) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(bits, layout, origin) else {
        unreachable!()
    };

    let expected_ordered: Vec<bool> = layout
        .offsets()
        .map(|offset| {
            let Some(pos) = bits.displace(&origin, offset) else {
                unreachable!()
            };
            let Some(bit) = bits.get(pos) else {
                unreachable!()
            };
            bit
        })
        .collect();
    let expected_ones: usize = expected_ordered.iter().filter(|&&b| b).count();

    let mut for_each_ones = 0_usize;
    array.for_each(|b| for_each_ones += usize::from(b));
    assert_eq!(for_each_ones, expected_ones);
    assert_eq!(
        array.reduce(0_usize, |acc, b| acc + usize::from(b)),
        expected_ones
    );
    assert_eq!(
        array.fold(Vec::new(), |mut acc, b| {
            acc.push(b);
            acc
        }),
        expected_ordered
    );
    assert_eq!(array.collect::<Vec<_>>(), expected_ordered);
    assert_eq!(
        array.map(|b| !b).collect::<Vec<_>>(),
        expected_ordered.iter().map(|&b| !b).collect::<Vec<_>>()
    );
}
