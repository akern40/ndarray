use hegel::{TestCase, generators as gs};
use nd_layout::{IndexSpace, Layout, RowMajorIndices, ShapeN};
use nd_strided::{MemoryRuns, StridedLayout, StridesN};

fn run_positions<const N: usize>(runs: MemoryRuns<N>) -> Vec<isize> {
    let mut positions = Vec::new();
    for run in runs {
        for step in 0..run.len() {
            let step = isize::try_from(step).unwrap_or(isize::MAX);
            positions.push(run.offset() + step);
        }
    }
    positions
}

#[test]
fn contiguous_layout_has_one_memory_run() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!()
    };
    let Some(runs) = layout.memory_runs() else {
        unreachable!()
    };

    assert_eq!(run_positions(runs), vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn row_strided_layout_has_one_run_per_row() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([4, 1])) else {
        unreachable!()
    };
    let Some(runs) = layout.memory_runs() else {
        unreachable!()
    };

    assert_eq!(run_positions(runs), vec![0, 1, 2, 4, 5, 6]);
}

#[test]
fn reversed_dense_layout_uses_positive_memory_order() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([6]), StridesN::new([-1])) else {
        unreachable!()
    };
    let Some(runs) = layout.memory_runs() else {
        unreachable!()
    };

    assert_eq!(run_positions(runs), vec![-5, -4, -3, -2, -1, 0]);
}

#[test]
fn spaced_layout_has_no_memory_runs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3]), StridesN::new([2])) else {
        unreachable!()
    };
    assert!(layout.memory_runs().is_none());
}

#[test]
fn broadcast_layout_has_no_memory_runs() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])) else {
        unreachable!()
    };
    assert!(layout.memory_runs().is_none());
}

#[hegel::test]
fn memory_runs_preserve_offset_multiset(tc: TestCase) {
    let shape: [usize; 2] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(1).max_value(3),
    ));
    let strides: [isize; 2] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };

    if let Some(runs) = layout.memory_runs() {
        let mut actual = run_positions(runs);
        let mut expected = RowMajorIndices::new(layout.shape())
            .map(|index| layout.offset_unchecked(&index))
            .collect::<Vec<_>>();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
}

#[hegel::test]
fn memory_runs_preserve_offset_multiset_3d(tc: TestCase) {
    let shape: [usize; 3] = tc.draw(gs::arrays(
        gs::integers::<usize>().min_value(1).max_value(2),
    ));
    let strides: [isize; 3] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-2).max_value(2),
    ));
    let Some(layout) = StridedLayout::try_new(ShapeN::new(shape), StridesN::new(strides)) else {
        unreachable!()
    };

    if let Some(runs) = layout.memory_runs() {
        let mut actual = run_positions(runs);
        let mut expected = RowMajorIndices::new(layout.shape())
            .map(|index| layout.offset_unchecked(&index))
            .collect::<Vec<_>>();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
}
