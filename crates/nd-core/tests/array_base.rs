use nd_alloc::{PagedStorage, VecStorage};
use nd_core::ArrayBase;
use nd_layout::{ShapeN, StridedLayout};
use nd_storage::MutAccess;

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
