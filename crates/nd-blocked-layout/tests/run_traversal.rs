use nd_blocked_layout::BlockedLayout;
use nd_core::{ArrayBase, RunTraversal};
use nd_layout::ShapeN;
use nd_paged_storage::PagedStorage;
use nd_slice_storage::SliceStorage;
use nd_storage::MutAccess;

fn contiguous_blocked_layout() -> BlockedLayout<2> {
    let Some(layout) =
        BlockedLayout::try_new(ShapeN::new([16, 16]), ShapeN::new([4, 4]), [64, 16], [4, 1])
    else {
        unreachable!()
    };
    layout
}

#[test]
fn run_traversal_covers_memory_contiguous_blocked_layout() {
    let data: Vec<_> = (0..256).collect();
    let storage = SliceStorage::new(&data);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_blocked_layout(), 0) else {
        unreachable!()
    };

    let values = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn run_traversal_covers_gapped_blocked_layout() {
    let data: Vec<_> = (0..320).collect();
    let Some(layout) =
        BlockedLayout::try_new(ShapeN::new([16, 16]), ShapeN::new([4, 4]), [80, 20], [4, 1])
    else {
        unreachable!()
    };
    let storage = SliceStorage::new(&data);
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let mut positional = array.iter().copied().collect::<Vec<_>>();
    let mut runs = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    positional.sort_unstable();
    runs.sort_unstable();
    assert_eq!(runs, positional);
}

fn paged_from_data(data: &[usize], page_len: usize) -> PagedStorage<usize> {
    let Some(mut storage) = PagedStorage::new_filled(data.len(), page_len, 0) else {
        unreachable!()
    };
    for (position, value) in data.iter().enumerate() {
        let Some(target) = storage.get_mut(&position) else {
            unreachable!()
        };
        *target = *value;
    }
    storage
}

#[test]
fn run_traversal_stitches_blocked_runs_across_pages() {
    let data: Vec<_> = (0..256).collect();
    let storage = paged_from_data(&data, 7);
    let Some(array) = ArrayBase::try_compose(storage, contiguous_blocked_layout(), 0) else {
        unreachable!()
    };

    let values = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn run_traversal_covers_memory_contiguous_rank_three_blocked_layout() {
    let data: Vec<_> = (0..512).collect();
    let Some(layout) = BlockedLayout::try_new(
        ShapeN::new([8, 8, 8]),
        ShapeN::new([2, 2, 2]),
        [128, 32, 8],
        [4, 2, 1],
    ) else {
        unreachable!()
    };
    let storage = SliceStorage::new(&data);
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let values = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn run_traversal_covers_gapped_rank_three_blocked_layout() {
    let data: Vec<_> = (0..638).collect();
    let Some(layout) = BlockedLayout::try_new(
        ShapeN::new([8, 8, 8]),
        ShapeN::new([2, 2, 2]),
        [160, 40, 10],
        [4, 2, 1],
    ) else {
        unreachable!()
    };
    let storage = SliceStorage::new(&data);
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let mut positional = array.iter().copied().collect::<Vec<_>>();
    let mut runs = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    positional.sort_unstable();
    runs.sort_unstable();
    assert_eq!(runs, positional);
}

#[test]
fn run_traversal_covers_rank_zero_blocked_layout() {
    let data = [7_usize];
    let Some(layout) = BlockedLayout::<0>::try_new(ShapeN::new([]), ShapeN::new([]), [], []) else {
        unreachable!()
    };
    let storage = SliceStorage::new(&data);
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let values = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}
