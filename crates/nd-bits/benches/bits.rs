use divan::Bencher;
use nd_bits::BitSlice;
use nd_core::ArrayView;
use nd_layout::{Order, ShapeN};
use nd_strided::StridedLayoutN;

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
    let words: Vec<usize> = (0..256)
        .map(|i: usize| i.wrapping_mul(0x5555_5555))
        .collect();
    let bit_len = words.len() * (usize::BITS as usize);
    let Some(bits) = BitSlice::new(&words, bit_len) else {
        unreachable!();
    };
    let Some(layout) = StridedLayoutN::contiguous(ShapeN::new([bit_len]), Order::RowMajor) else {
        unreachable!();
    };
    let Some(array) = ArrayView::try_new(&bits, layout, 0) else {
        unreachable!();
    };

    bench_with(
        bencher,
        || array,
        |arr| {
            arr.iter_ord(Order::RowMajor)
                .fold(0_usize, |acc, bit| acc + usize::from(bit))
        },
    );
}
