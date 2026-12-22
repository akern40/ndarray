extern crate alloc;

use alloc::collections::BTreeMap;

use hegel::{TestCase, generators as gs};
use nd_core::ArrayView;
use nd_layout::{LaneLayout, Order, ShapeN};
use nd_storage::{Cursor, CursorStorage, Storage};
use nd_strided::{StridedLayout, StridesN};

struct SparseVec {
    entries: BTreeMap<usize, i32>,
    len: usize,
}

#[derive(Clone, Copy)]
struct SparseCursor {
    entries: *const BTreeMap<usize, i32>,
    len: usize,
    position: usize,
}

impl Storage for SparseVec {
    type Elem = i32;

    fn displace(&self, position: usize, offset: isize) -> Option<usize> {
        position
            .checked_add_signed(offset)
            .filter(|&position| position <= self.len)
    }
}

unsafe impl CursorStorage for SparseVec {
    type Cursor = SparseCursor;

    fn cursor_len(&self) -> usize {
        self.len
    }

    unsafe fn cursor_at(&self, pos: usize) -> SparseCursor {
        SparseCursor {
            entries: &raw const self.entries,
            len: self.len,
            position: pos,
        }
    }
}

impl Cursor for SparseCursor {
    type Elem = i32;
    type Item<'a> = i32;

    unsafe fn advance(&mut self, stride: isize) {
        self.position = self.position.wrapping_add_signed(stride);
    }

    unsafe fn read<'a>(&self) -> i32
    where
        Self: 'a,
    {
        assert!(self.position < self.len);
        let entries = unsafe { &*self.entries };
        entries.get(&self.position).copied().unwrap_or(0)
    }
}

#[test]
fn absent_positions_read_as_the_implicit_value() {
    let storage = SparseVec {
        entries: BTreeMap::from([(1, 7), (4, 9)]),
        len: 6,
    };
    let layout = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])).unwrap();
    let array = ArrayView::try_new(&storage, layout, 0).unwrap();

    assert_eq!(array.get(&[0, 1]), Some(7));
    assert_eq!(array.get(&[0, 2]), Some(0));
    let values: Vec<_> = array.iter_ord(Order::RowMajor).collect();
    assert_eq!(values, [0, 7, 0, 0, 9, 0]);
}

#[hegel::test]
fn placement_accepts_exactly_the_layouts_inside_the_storage(tc: TestCase) {
    let len = tc.draw(gs::integers::<usize>().max_value(12));
    let lane_len = tc.draw(gs::integers::<usize>().max_value(5));
    let stride = tc.draw(gs::integers::<isize>().min_value(-4).max_value(4));
    let zero = tc.draw(gs::integers::<usize>().max_value(14));
    let storage = SparseVec {
        entries: (0..len)
            .step_by(3)
            .map(|position| (position, i32::try_from(position + 1).unwrap()))
            .collect(),
        len,
    };
    let expected: Option<Vec<i32>> = (0..lane_len)
        .map(|index| {
            let offset = isize::try_from(index).unwrap() * stride;
            let position = zero
                .checked_add_signed(offset)
                .filter(|&position| position < len)?;
            Some(storage.entries.get(&position).copied().unwrap_or(0))
        })
        .collect();
    let expected = expected.filter(|_| zero <= len);

    let layout = LaneLayout::try_new(lane_len, stride).unwrap();
    let values = ArrayView::try_new(&storage, layout, zero)
        .map(|array| array.iter_ord(Order::RowMajor).collect::<Vec<_>>());
    assert_eq!(values, expected);
}
