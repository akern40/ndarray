use hegel::{TestCase, generators as gs};
use nd_layout::UnitStrideRuns;

fn enumerate_virtual_offsets(lengths: [[usize; 2]; 2], strides: [[isize; 2]; 2]) -> Vec<isize> {
    let mut offsets = vec![0_isize];
    for axis in 0..2 {
        for part in 0..2 {
            let len = lengths[axis][part];
            let stride = strides[axis][part];
            let mut next = Vec::new();
            for base in &offsets {
                for step in 0..len {
                    next.push(*base + step.cast_signed() * stride);
                }
            }
            offsets = next;
        }
    }
    offsets
}

#[hegel::test]
fn virtual_unit_runs_preserve_offset_multiset(tc: TestCase) {
    let first_len: usize = tc.draw(gs::integers::<usize>().min_value(2).max_value(3));
    let remaining_lengths: [usize; 3] = tc.draw(gs::arrays(gs::integers::<usize>().max_value(3)));
    let remaining_strides: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(1).max_value(5),
    ));
    let lengths = [
        [first_len, remaining_lengths[0]],
        [remaining_lengths[1], remaining_lengths[2]],
    ];
    let strides = [
        [1, remaining_strides[0]],
        [remaining_strides[1], remaining_strides[2]],
    ];

    let Some(runs) = UnitStrideRuns::<2, 2>::from_virtual_axes(lengths, strides) else {
        unreachable!()
    };
    let mut actual = Vec::new();
    for run in runs {
        for step in 0..run.len() {
            actual.push(run.offset() + step.cast_signed());
        }
    }
    let mut expected = enumerate_virtual_offsets(lengths, strides);
    actual.sort_unstable();
    expected.sort_unstable();

    assert_eq!(actual, expected);
}
