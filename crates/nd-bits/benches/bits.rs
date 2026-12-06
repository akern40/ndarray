use divan::Bencher;
use nd_bits::BitSlice;
use nd_core::ArrayBase;
use nd_layout::ShapeN;
use nd_strided::{StridedLayout, StridesN};

const ROWS: usize = 128;
const COLS: usize = 128;

fn main() {
    divan::main();
}

#[expect(
    clippy::disallowed_methods,
    reason = "centralized helper that black-boxes benchmark inputs"
)]
fn bench_with<I, O, G, B>(bencher: Bencher<'_, '_>, mut gen_input: G, routine: B)
where
    G: FnMut() -> I,
    B: FnMut(I) -> O,
{
    bencher
        .with_inputs(|| divan::black_box(gen_input()))
        .bench_local_values(routine);
}

#[divan::bench]
fn bit_slice_contiguous_reduce_ones(bencher: Bencher<'_, '_>) {
    let total_bits = ROWS * COLS;
    let words: Vec<u64> = (0..(total_bits / 64) as u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .collect();
    let Some(bits) = BitSlice::new(&words, total_bits) else {
        unreachable!()
    };
    let Some(layout) = StridedLayout::try_new(
        ShapeN::new([ROWS, COLS]),
        StridesN::new([COLS.cast_signed(), 1]),
    ) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(bits, layout, 0) else {
        unreachable!()
    };
    let expected: usize = words.iter().map(|w| w.count_ones() as usize).sum();
    assert_eq!(
        array.reduce(0_usize, |acc, b| acc + usize::from(b)),
        expected
    );

    bench_with(
        bencher,
        || &array,
        |array| array.reduce(0_usize, |acc, b| acc + usize::from(b)),
    );
}
