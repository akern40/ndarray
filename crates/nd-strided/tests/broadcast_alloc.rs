use core::hint::black_box;

use nd_layout::{Broadcast, CoBroadcast, CoBroadcastTo, ShapeN};
use nd_strided::{StridedLayoutN, StridesN};

#[path = "../../../test-support/counting_allocator.rs"]
mod counting_allocator;

use counting_allocator::{CountingAllocator, count_allocations};

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn fixed_broadcast_does_not_allocate() {
    let lhs = black_box(ShapeN::new([2, 1, 3, 1]));
    let rhs = black_box(ShapeN::new([1, 5, 1, 7]));
    let short = black_box(ShapeN::new([3, 1]));
    let src = black_box(StridedLayoutN::row_major(short).unwrap());
    let dst = black_box(ShapeN::new([2, 3, 7]));
    let ((inferred, explicit, layout), allocations) = count_allocations(|| {
        (
            black_box(lhs.co_broadcast(&rhs)),
            black_box(short.co_broadcast_to::<ShapeN<5>>(&rhs)),
            black_box(src.broadcast_to(dst)),
        )
    });
    assert_eq!(allocations, 0);
    assert_eq!(inferred, Some(ShapeN::new([2, 5, 3, 7])));
    assert_eq!(explicit, Some(ShapeN::new([1, 1, 5, 3, 7])));
    assert_eq!(
        layout,
        StridedLayoutN::try_new(dst, StridesN::new([0, 1, 0]))
    );
}
