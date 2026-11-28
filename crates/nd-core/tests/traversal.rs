use nd_core::{PositionalTraversal, RefTraversal, SliceView};
use nd_layout::{ShapeN, StridedLayout};
use nd_storage::{RefAccess, SliceStorage};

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
