extern crate alloc;

use alloc::collections::BTreeSet;

use hegel::{TestCase, generators as gs};
use nd_layout::{InBounds, Layout, Offsets, Order, ShapeN};
use nd_strided::{StridedLayout, StridesN};

#[test]
fn exact_chunks_windows_and_axis_chunks_edge_cases() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([4, 5]), StridesN::new([5, 1])) else {
        unreachable!();
    };

    assert_eq!(
        InBounds::unplaced(layout)
            .exact_chunks_plan(&ShapeN::new([0, 2]))
            .map(InBounds::into_inner),
        None
    );
    assert_eq!(
        InBounds::unplaced(layout)
            .windows_plan(&ShapeN::new([2, 0]))
            .map(InBounds::into_inner),
        None
    );
    assert_eq!(
        InBounds::unplaced(layout)
            .axis_chunks_plan(0, 0)
            .map(InBounds::into_inner),
        None
    );
    assert_eq!(
        InBounds::unplaced(layout)
            .axis_chunks_plan(2, 2)
            .map(InBounds::into_inner),
        None
    );

    let Some(empty_chunks) = InBounds::unplaced(layout)
        .exact_chunks_plan(&ShapeN::new([5, 2]))
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };
    assert!(empty_chunks.is_empty());
    assert_eq!(empty_chunks.len(), Some(0));

    let Some(empty_windows) = InBounds::unplaced(layout)
        .windows_plan(&ShapeN::new([2, 6]))
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };
    assert!(empty_windows.is_empty());
    assert_eq!(empty_windows.len(), Some(0));

    let Some(chunks) = InBounds::unplaced(layout)
        .exact_chunks_plan(&ShapeN::new([2, 2]))
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };
    assert_eq!(chunks.len(), Some(4));
    let chunk_starts: Vec<_> = Offsets::new(chunks.outer(), Order::RowMajor).collect();
    assert_eq!(chunk_starts, vec![0, 2, 10, 12]);

    let Some(axis_chunks) = InBounds::unplaced(layout)
        .axis_chunks_plan(1, 2)
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };
    assert_eq!(axis_chunks.len(), 3);
    assert_eq!(axis_chunks.full_count(), 2);
    assert_eq!(axis_chunks.chunk_at(0).map(|(_, off)| off), Some(0));
    assert_eq!(axis_chunks.chunk_at(1).map(|(_, off)| off), Some(2));
    assert_eq!(axis_chunks.chunk_at(2).map(|(_, off)| off), Some(4));
    assert_eq!(axis_chunks.chunk_at(3), None);

    let Some(empty_layout) = StridedLayout::try_new(ShapeN::new([0, 5]), StridesN::new([5, 1]))
    else {
        unreachable!();
    };
    let Some(empty_axis_chunks) = InBounds::unplaced(empty_layout)
        .axis_chunks_plan(0, 2)
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };
    assert!(empty_axis_chunks.is_empty());
    assert_eq!(empty_axis_chunks.chunk_at(0), None);
}

#[hegel::test]
fn exact_chunks_are_disjoint_and_within_layout_offsets(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let s0: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let s1: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let c0: usize = tc.draw(gs::integers().min_value(1).max_value(6));
    let c1: usize = tc.draw(gs::integers().min_value(1).max_value(6));

    let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
    else {
        unreachable!();
    };
    let Some(plan) = InBounds::unplaced(layout)
        .exact_chunks_plan(&ShapeN::new([c0, c1]))
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };

    let expected_count = (d0 / c0) * (d1 / c1);
    assert_eq!(plan.len(), Some(expected_count));

    let valid: BTreeSet<isize> = Offsets::new(&layout, Order::RowMajor).collect();
    let mut seen = BTreeSet::new();
    let (outer, inner) = plan.into_parts();
    for base in Offsets::new(&outer, Order::RowMajor) {
        for rel in Offsets::new(&inner, Order::RowMajor) {
            let offset = base + rel;
            assert!(valid.contains(&offset));
            if layout.is_unique() {
                assert!(seen.insert(offset));
            }
        }
    }
    if layout.is_unique() {
        assert_eq!(seen.len(), expected_count * c0 * c1);
    }
}

#[hegel::test]
fn windows_cover_valid_offsets_and_preserve_uniqueness(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let s0: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let s1: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let w0: usize = tc.draw(gs::integers().min_value(1).max_value(6));
    let w1: usize = tc.draw(gs::integers().min_value(1).max_value(6));

    let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
    else {
        unreachable!();
    };
    let Some(plan) = InBounds::unplaced(layout)
        .windows_plan(&ShapeN::new([w0, w1]))
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };

    let expected_count = if w0 <= d0 && w1 <= d1 {
        (d0 - w0 + 1) * (d1 - w1 + 1)
    } else {
        0
    };
    assert_eq!(plan.len(), Some(expected_count));

    let valid: BTreeSet<isize> = Offsets::new(&layout, Order::RowMajor).collect();
    let (outer, inner) = plan.into_parts();
    if expected_count > 0 && layout.is_unique() {
        assert!(inner.is_unique());
    }
    for base in Offsets::new(&outer, Order::RowMajor) {
        for rel in Offsets::new(&inner, Order::RowMajor) {
            assert!(valid.contains(&(base + rel)));
        }
    }
}

#[hegel::test]
fn axis_chunks_partition_all_layout_offsets(tc: TestCase) {
    let d0: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let d1: usize = tc.draw(gs::integers().min_value(0).max_value(6));
    let s0: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let s1: isize = tc.draw(gs::integers().min_value(-20).max_value(20));
    let axis: usize = tc.draw(gs::integers().min_value(0).max_value(1));
    let chunk_size: usize = tc.draw(gs::integers().min_value(1).max_value(7));

    let Some(layout) = StridedLayout::try_new(ShapeN::new([d0, d1]), StridesN::new([s0, s1]))
    else {
        unreachable!();
    };
    let Some(plan) = InBounds::unplaced(layout)
        .axis_chunks_plan(axis, chunk_size)
        .map(InBounds::into_inner)
    else {
        unreachable!();
    };

    let mut visited = Vec::new();
    for i in 0..plan.len() {
        let Some((chunk, base)) = plan.chunk_at(i) else {
            unreachable!();
        };
        for rel in Offsets::new(&chunk, Order::RowMajor) {
            visited.push(base + rel);
        }
    }
    visited.sort_unstable();

    let mut expected: Vec<_> = Offsets::new(&layout, Order::RowMajor).collect();
    expected.sort_unstable();
    assert_eq!(visited, expected);
}
