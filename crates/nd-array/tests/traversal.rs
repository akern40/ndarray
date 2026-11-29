use nd_array::{SliceView, SliceViewExt};
use nd_core::{ArrayBase, PositionalTraversal, RefTraversal, RunTraversal};
use nd_layout::ShapeN;
use nd_paged_storage::PagedStorage;
use nd_slice_storage::SliceStorage;
use nd_storage::{MutAccess, RefAccess};
use nd_strided_layout::StridedLayout;

struct ObservedPlan {
    tag: usize,
}

struct ObservedIter<'a, 'data>
where
    'data: 'a,
{
    tag: usize,
    inner:
        <PositionalTraversal as RefTraversal<SliceStorage<'data, usize>, StridedLayout<1>>>::Iter<
            'a,
        >,
}

impl<'data> RefTraversal<SliceStorage<'data, usize>, StridedLayout<1>> for ObservedPlan {
    type Iter<'a>
        = ObservedIter<'a, 'data>
    where
        SliceStorage<'data, usize>: 'a,
        StridedLayout<1>: 'a,
        Self: 'a;

    fn iter<'a>(
        self,
        storage: &'a SliceStorage<'data, usize>,
        layout: &'a StridedLayout<1>,
        zero_position: &'a usize,
    ) -> Self::Iter<'a>
    where
        Self: 'a,
    {
        ObservedIter {
            tag: self.tag,
            inner: RefTraversal::iter(PositionalTraversal, storage, layout, zero_position),
        }
    }
}

impl<'a, 'data> Iterator for ObservedIter<'a, 'data>
where
    'data: 'a,
{
    type Item = <SliceStorage<'data, usize> as RefAccess>::Ref<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        let _ = self.tag;
        self.inner.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

#[test]
fn downstream_plan_types_can_wrap_positional_traversal() {
    let data = [10, 11, 12];
    let layout = StridedLayout::try_new(ShapeN::new([3]), [1]);
    assert!(layout.is_some());
    if let Some(layout) = layout {
        let view = SliceView::try_new(&data, layout, 0);
        assert!(view.is_some());
        if let Some(view) = view {
            let mut values = view
                .iter_with(ObservedPlan { tag: 7 })
                .copied()
                .collect::<Vec<_>>();
            values.sort_unstable();
            assert_eq!(values, [10, 11, 12]);
        }
    }
}

#[test]
fn run_traversal_covers_gapped_rows() {
    let data: Vec<_> = (0..8).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    let values = view.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, vec![0, 1, 2, 4, 5, 6]);
}

#[test]
fn run_traversal_coalesces_permuted_dense_layouts_in_memory_order() {
    let data: Vec<_> = (0..24).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3, 4]), [4, 8, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    let values = view.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, data);
}

#[test]
fn run_traversal_fold_continues_correctly_after_next() {
    let data: Vec<_> = (0..8).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };
    let mut iter = view.iter_with(RunTraversal);
    assert_eq!(iter.next().copied(), Some(0));

    let values = iter.copied().collect::<Vec<_>>();
    assert_eq!(values, vec![1, 2, 4, 5, 6]);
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
fn run_traversal_falls_back_without_unit_stride_evidence() {
    let data: Vec<_> = (0..15).collect();
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [2, 6]) else {
        unreachable!()
    };
    let Some(view) = SliceView::try_new(&data, layout, 0) else {
        unreachable!()
    };

    let values = view.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(values, vec![0, 6, 12, 2, 8, 14]);
}

#[test]
fn short_run_traversal_crosses_page_boundaries() {
    let data: Vec<_> = (0..10).collect();
    let storage = paged_from_data(&data, 3);
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let pulled = array.iter_with(RunTraversal).copied().collect::<Vec<_>>();
    assert_eq!(pulled, vec![0, 1, 2, 4, 5, 6]);

    let folded = array
        .iter_with(RunTraversal)
        .fold(Vec::new(), |mut values, value| {
            values.push(*value);
            values
        });
    assert_eq!(folded, pulled);
}

#[test]
fn short_run_traversal_fold_continues_correctly_after_next() {
    let data: Vec<_> = (0..10).collect();
    let storage = paged_from_data(&data, 2);
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), [4, 1]) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };
    let mut iter = array.iter_with(RunTraversal);
    assert_eq!(iter.next().copied(), Some(0));

    let rest = iter.fold(Vec::new(), |mut values, value| {
        values.push(*value);
        values
    });
    assert_eq!(rest, vec![1, 2, 4, 5, 6]);
}

#[test]
fn short_run_traversal_covers_a_fragmented_contiguous_layout() {
    let data: Vec<_> = (0..17).collect();
    let storage = paged_from_data(&data, 5);
    let Some(layout) = StridedLayout::try_new(ShapeN::new([17]), [1]) else {
        unreachable!()
    };
    let Some(array) = ArrayBase::try_compose(storage, layout, 0) else {
        unreachable!()
    };

    let folded = array
        .iter_with(RunTraversal)
        .fold(Vec::new(), |mut values, value| {
            values.push(*value);
            values
        });
    assert_eq!(folded, data);
}
