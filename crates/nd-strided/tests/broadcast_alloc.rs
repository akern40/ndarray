use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::hint::black_box;
use std::alloc::System;

use nd_layout::{Broadcast, CoBroadcast, CoBroadcastTo, ShapeN};
use nd_strided::{StridedLayoutN, StridesN};

struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get().map(|n| n + 1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[test]
fn fixed_broadcast_does_not_allocate() {
    let lhs = black_box(ShapeN::new([2, 1, 3, 1]));
    let rhs = black_box(ShapeN::new([1, 5, 1, 7]));
    let short = black_box(ShapeN::new([3, 1]));
    let src = black_box(StridedLayoutN::row_major(short).unwrap());
    let dst = black_box(ShapeN::new([2, 3, 7]));
    ALLOCATIONS.set(Some(0));
    let inferred = black_box(lhs.co_broadcast(&rhs));
    let explicit = black_box(short.co_broadcast_to::<ShapeN<5>>(&rhs));
    let layout = black_box(src.broadcast_to(dst));
    let allocations = ALLOCATIONS.replace(None);
    assert_eq!(allocations, Some(0));
    assert_eq!(inferred, Some(ShapeN::new([2, 5, 3, 7])));
    assert_eq!(explicit, Some(ShapeN::new([1, 1, 5, 3, 7])));
    assert_eq!(
        layout,
        StridedLayoutN::try_new(dst, StridesN::new([0, 1, 0]))
    );
}
