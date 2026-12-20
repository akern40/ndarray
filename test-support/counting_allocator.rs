use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

pub(super) struct CountingAllocator;

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|count| count.set(count.get().map(|n| n + 1)));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

pub(super) fn count_allocations<T, F: FnOnce() -> T>(f: F) -> (T, usize) {
    struct Reset;

    impl Drop for Reset {
        fn drop(&mut self) {
            ALLOCATIONS.set(None);
        }
    }

    ALLOCATIONS.with(|count| {
        assert_eq!(count.get(), None);
        count.set(Some(0));
    });
    let _reset = Reset;
    let result = f();
    (result, ALLOCATIONS.get().unwrap_or_else(|| unreachable!()))
}
