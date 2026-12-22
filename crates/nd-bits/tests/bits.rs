use hegel::TestCase;
use hegel::generators as gs;
use nd_bits::BitSlice;
use nd_core::ArrayView;
use nd_iter::{IntoNdIter, NdIter};
use nd_layout::{Extent, Layout, Offsets, Order, ShapeN};
use nd_storage::Storage;
use nd_strided::{StridedLayout, StridedLayoutN, StridesN};

#[test]
fn bit_slice_cursor_traversal_and_collect_across_word_types() {
    let usize_words = [0b1011_0101_usize];
    let bits = BitSlice::from_offset(&usize_words, 1, 6).unwrap();
    let layout = StridedLayoutN::contiguous(ShapeN::new([2, 3]), Order::RowMajor).unwrap();
    let array = ArrayView::try_new(&bits, layout, 0).unwrap();

    let collected: Vec<bool> = array.collect_ord(Order::RowMajor);
    assert_eq!(collected, vec![false, true, false, true, true, false]);

    let ones = array
        .iter_ord(Order::RowMajor)
        .fold(0_usize, |acc, bit| acc + usize::from(bit));
    assert_eq!(ones, 3);

    let byte_words = [0b0110_1010_u8, 0b0000_0101_u8];
    let byte_bits = BitSlice::from_offset(&byte_words, 2, 10).unwrap();
    let byte_layout = StridedLayoutN::contiguous(ShapeN::new([2, 5]), Order::RowMajor).unwrap();
    let byte_array = ArrayView::try_new(&byte_bits, byte_layout, 0).unwrap();
    let expected: Vec<bool> = (0..10).map(|i| byte_bits.get(i).unwrap()).collect();
    let actual: Vec<bool> = byte_array.collect_ord(Order::RowMajor);
    assert_eq!(actual, expected);

    let u64_words = [0b1010_0110_u64];
    let u64_bits = BitSlice::new(&u64_words, 8).unwrap();
    let u64_layout = StridedLayoutN::contiguous(ShapeN::new([8]), Order::RowMajor).unwrap();
    let u64_array = ArrayView::try_new(&u64_bits, u64_layout, 0).unwrap();
    let flipped: Vec<u8> = u64_array
        .into_iter_ord(Order::RowMajor)
        .map(|b| u8::from(!b))
        .into_iter()
        .collect();
    assert_eq!(flipped, vec![1, 0, 0, 1, 1, 0, 1, 0]);
}

#[hegel::test]
fn bit_slice_traversal_matches_direct_lookup_3d(tc: TestCase) {
    let d0 = tc.draw(gs::integers::<usize>().min_value(0).max_value(4));
    let d1 = tc.draw(gs::integers::<usize>().min_value(0).max_value(4));
    let d2 = tc.draw(gs::integers::<usize>().min_value(0).max_value(4));
    let s0 = tc.draw(gs::integers::<isize>().min_value(-8).max_value(8));
    let s1 = tc.draw(gs::integers::<isize>().min_value(-8).max_value(8));
    let s2 = tc.draw(gs::integers::<isize>().min_value(-8).max_value(8));
    let bit_offset = tc.draw(gs::integers::<usize>().min_value(0).max_value(19));
    let words: [usize; 8] = [
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
        tc.draw(gs::integers::<usize>()),
    ];

    let layout = StridedLayout::try_new(ShapeN::new([d0, d1, d2]), StridesN::new([s0, s1, s2]))
        .expect("bounded 3d layout should be valid");

    let Extent {
        min: min_off,
        max: max_off,
    } = layout.extent().unwrap_or(Extent::ORIGIN);
    let zero_position = usize::try_from(-min_off.min(0)).unwrap();
    let bit_len = zero_position + usize::try_from(max_off.max(0)).unwrap() + 1;
    let bits = BitSlice::from_offset(&words, bit_offset, bit_len).unwrap();
    let array = ArrayView::try_new(&bits, layout, zero_position).unwrap();

    let expected: Vec<bool> = Offsets::new(&layout, Order::RowMajor)
        .map(|off| {
            let pos = bits.displace(zero_position, off).unwrap();
            bits.get(pos).unwrap()
        })
        .collect();

    let collected: Vec<bool> = array.collect_ord(Order::RowMajor);
    assert_eq!(collected, expected);

    let expected_ones = expected.iter().filter(|&&b| b).count();
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_usize, |acc, b| acc + usize::from(b)),
        expected_ones
    );
    assert_eq!(
        array
            .iter_ord(Order::RowMajor)
            .fold(0_usize, |acc, b| acc + usize::from(b)),
        expected_ones
    );
}
