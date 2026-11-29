use hegel::{TestCase, generators as gs};
use nd_core::ArrayBase;
use nd_layout::{IndexSpace, Layout, ShapeN};
use nd_paged_storage::PagedStorage;
use nd_slice_storage::SliceStorage;
use nd_storage::MutAccess;
use nd_strided_layout::StridedLayout;
use nd_vec_storage::VecStorage;

fn sorted(values: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    values.sort_unstable();
    values
}

fn position(origin: usize, offset: isize) -> Option<usize> {
    if offset >= 0 {
        origin.checked_add(usize::try_from(offset).ok()?)
    } else {
        origin.checked_sub(offset.unsigned_abs())
    }
}

fn paged_from_data(data: &[usize], page_len: usize) -> PagedStorage<usize> {
    let Some(mut storage) = PagedStorage::new_filled(data.len(), page_len, 0) else {
        unreachable!()
    };
    for (position, value) in data.iter().enumerate() {
        if let Some(element) = storage.get_mut(&position) {
            *element = *value;
        }
    }
    storage
}

#[hegel::test]
fn unordered_iteration_occurrences_match_across_storage_types(tc: TestCase) {
    let shape: ShapeN<2> = ShapeN::new(tc.draw(gs::arrays(gs::integers::<usize>().max_value(3))));
    tc.assume(shape.as_array().iter().all(|len| *len > 0));
    let strides: [isize; 2] = tc.draw(gs::arrays(
        gs::integers::<isize>().min_value(-3).max_value(3),
    ));
    let len = tc.draw(gs::integers::<usize>().min_value(1).max_value(24));
    let origin = tc.draw(gs::integers::<usize>().max_value(len));
    let page_len = tc.draw(gs::integers::<usize>().min_value(1).max_value(4));
    let data: Vec<usize> = (0..len).collect();
    let layout = StridedLayout::try_new(shape, strides);

    assert!(layout.is_some());
    if let Some(layout) = layout {
        let slice_array = ArrayBase::try_compose(SliceStorage::new(&data), layout, origin);
        tc.assume(slice_array.is_some());
        if let Some(slice_array) = slice_array {
            let mut expected = Vec::new();
            for index in layout.indices() {
                let offset = layout.offset(&index);
                assert!(offset.is_some());
                if let Some(offset) = offset {
                    let expected_position = position(origin, offset);
                    assert!(expected_position.is_some());
                    if let Some(expected_position) = expected_position {
                        expected.push(data[expected_position]);
                    }
                }
            }
            let expected = sorted(expected);

            let vec_array = ArrayBase::try_compose(VecStorage::from(data.clone()), layout, origin);
            let paged_array =
                ArrayBase::try_compose(paged_from_data(&data, page_len), layout, origin);
            assert!(vec_array.is_some());
            assert!(paged_array.is_some());

            assert_eq!(sorted(slice_array.iter().copied()), expected);
            if let Some(vec_array) = vec_array {
                assert_eq!(sorted(vec_array.iter().copied()), expected);
            }
            if let Some(paged_array) = paged_array {
                assert_eq!(sorted(paged_array.iter().copied()), expected);
            }
        }
    }
}

#[test]
fn vec_storage_composes_with_layouts() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 2]), [2, 1]).unwrap();
    let storage = VecStorage::from(vec![0, 1, 2, 3]);
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    assert_eq!(array.get(&[0, 0]), Some(&0));
    assert_eq!(array.get(&[1, 1]), Some(&3));
    assert_eq!(array.get(&[2, 0]), None);
}

#[test]
fn paged_storage_composes_with_layouts() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 2]), [3, 1]).unwrap();
    let mut storage = PagedStorage::new_filled(6, 2, 0).unwrap();
    for position in 0..6 {
        if let Some(value) = storage.get_mut(&position) {
            *value = position;
        }
    }
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    assert_eq!(array.get(&[0, 0]), Some(&0));
    assert_eq!(array.get(&[0, 1]), Some(&1));
    assert_eq!(array.get(&[1, 0]), Some(&3));
    assert_eq!(array.get(&[1, 1]), Some(&4));
    assert_eq!(sorted(array.iter().copied()), [0, 1, 3, 4]);
}

#[test]
fn mutable_owned_compositions_write_through_layouts() {
    let layout = StridedLayout::try_new(ShapeN::new([2]), [1]).unwrap();
    let storage = VecStorage::from(vec![10, 20]);
    let mut array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    if let Some(value) = array.get_mut(&[1]) {
        *value = 40;
    }

    assert_eq!(array.get(&[1]), Some(&40));
}

struct HoleStorage {
    data: [Option<usize>; 3],
}

impl HoleStorage {
    fn new() -> Self {
        Self {
            data: [Some(10), None, Some(30)],
        }
    }
}

impl nd_storage::PositionSpace for HoleStorage {
    type Position = usize;

    fn displace(&self, position: &Self::Position, offset: isize) -> Option<Self::Position> {
        if *position > self.data.len() {
            return None;
        }
        let position = if offset >= 0 {
            position.checked_add(usize::try_from(offset).ok()?)
        } else {
            position.checked_sub(offset.unsigned_abs())
        }?;
        (position <= self.data.len()).then_some(position)
    }
}

impl nd_storage::Storage for HoleStorage {
    type Elem = usize;
}

impl nd_storage::RefAccess for HoleStorage {
    type Ref<'s>
        = &'s usize
    where
        Self: 's;

    fn get(&self, position: &Self::Position) -> Option<Self::Ref<'_>> {
        self.data.get(*position)?.as_ref()
    }
}

#[test]
fn composition_scans_every_logical_position() {
    let layout = StridedLayout::try_new(ShapeN::new([3]), [1]).unwrap();
    let storage = HoleStorage::new();

    assert!(ArrayBase::try_compose(storage, layout, 0).is_none());
}

#[test]
fn composition_can_skip_unbacked_positions_outside_the_layout_image() {
    let layout = StridedLayout::try_new(ShapeN::new([2]), [2]).unwrap();
    let storage = HoleStorage::new();
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    assert_eq!(array.get(&[0]), Some(&10));
    assert_eq!(array.get(&[1]), Some(&30));
}

#[test]
fn iter_matches_indexed_iteration_occurrences() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 2]), [1, 2]).unwrap();
    let storage = VecStorage::from(vec![10, 11, 12, 13]);
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    let expected = [10, 12, 11, 13];
    let indexed = array
        .indexed_iter()
        .map(|(_, value)| *value)
        .collect::<Vec<_>>();

    assert_eq!(sorted(array.iter().copied()), sorted(expected));
    assert_eq!(sorted(indexed), sorted(expected));
    assert_eq!(sorted((&array).into_iter().copied()), sorted(expected));
}

#[test]
fn iteration_supports_aliased_shared_positions() {
    let layout = StridedLayout::try_new(ShapeN::new([3]), [0]).unwrap();
    let storage = VecStorage::from(vec![42]);
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    assert_eq!(array.iter().copied().collect::<Vec<_>>(), [42, 42, 42]);
}

#[test]
fn indexed_iteration_yields_logical_indices_with_elements() {
    let layout = StridedLayout::try_new(ShapeN::new([2, 2]), [2, 1]).unwrap();
    let storage = VecStorage::from(vec![10, 11, 12, 13]);
    let array = ArrayBase::try_compose(storage, layout, 0).unwrap();

    let mut values = array
        .indexed_iter()
        .map(|(index, value)| (index, *value))
        .collect::<Vec<_>>();
    values.sort_unstable();
    assert_eq!(
        values,
        [([0, 0], 10), ([0, 1], 11), ([1, 0], 12), ([1, 1], 13)]
    );
}
