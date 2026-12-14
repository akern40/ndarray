use hegel::{TestCase, generators as gs};
use nd_core::ArrayRef;
use nd_layout::{Order, ShapeN};
use nd_owned::OwnedBuf;
use nd_shared::{ArcArray, RcArray};
use nd_storage::PtrCursor;
use nd_strided::{StridedLayout, StridedLayoutN, StridesN};

fn sum_erased(arr: &ArrayRef<PtrCursor<i32>, StridedLayoutN<2>>) -> i32 {
    arr.iter_ord(Order::RowMajor).fold(0, |acc, &x| acc + x)
}

#[test]
fn arc_array_shares_clones_on_write_and_unwraps() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([3, 1])) else {
        unreachable!();
    };
    let buf = OwnedBuf::from(vec![1_i32, 2, 3, 4, 5, 6]);
    let Some(mut a) = ArcArray::try_new(buf, layout, 0) else {
        unreachable!();
    };

    assert!(a.is_unique());
    assert_eq!(a.strong_count(), 1);
    assert_eq!(sum_erased(&a), 21);

    let b = a.clone();
    assert!(!a.is_unique());
    assert_eq!(a.strong_count(), 2);
    assert_eq!(b.strong_count(), 2);

    let Err(b) = b.try_into_owned() else {
        unreachable!();
    };

    if let Some(slot) = a.get_mut(&[0, 1]) {
        *slot = 20;
    }

    assert!(a.is_unique());
    assert!(b.is_unique());
    assert_eq!(sum_erased(&a), 39);
    assert_eq!(sum_erased(&b), 21);

    let Ok(owned) = a.try_into_owned() else {
        unreachable!();
    };
    assert_eq!(sum_erased(&owned), 39);
}

#[test]
fn rc_array_shares_clones_on_write_and_rebases_negative_strides() {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([-3, -1])) else {
        unreachable!();
    };
    let buf = OwnedBuf::from(vec![10_i32, 20, 30, 40, 50, 60]);
    let Some(mut a) = RcArray::try_new(buf, layout, 5) else {
        unreachable!();
    };

    assert_eq!(a.get(&[0, 0]), Some(&60));
    assert_eq!(a.get(&[1, 2]), Some(&10));

    let b = a.clone();
    assert_eq!(a.strong_count(), 2);

    if let Some(slot) = a.get_mut(&[1, 2]) {
        *slot = 99;
    }

    assert!(a.is_unique());
    assert!(b.is_unique());
    assert_eq!(a.get(&[1, 2]), Some(&99));
    assert_eq!(b.get(&[1, 2]), Some(&10));
    assert_eq!(
        a.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![60, 50, 40, 30, 20, 99]
    );
    assert_eq!(
        b.collect_ord::<Vec<_>>(Order::RowMajor),
        vec![60, 50, 40, 30, 20, 10]
    );

    let Ok(owned) = b.try_into_owned() else {
        unreachable!();
    };
    assert_eq!(owned.get(&[0, 0]), Some(&60));
}

#[hegel::test]
fn shared_arrays_isolate_writes_across_clones(tc: TestCase) {
    let values: Vec<i32> = tc.draw(
        gs::vecs(gs::integers::<i32>().min_value(-1000).max_value(1000))
            .min_size(1)
            .max_size(32),
    );
    let idx = tc.draw(
        gs::integers::<usize>()
            .min_value(0)
            .max_value(values.len() - 1),
    );
    let delta = tc.draw(gs::integers::<i32>().min_value(-100).max_value(100));

    let Some(layout) = StridedLayout::try_new(ShapeN::new([values.len()]), StridesN::new([1]))
    else {
        unreachable!();
    };

    let Some(mut arc_a) = ArcArray::try_new(OwnedBuf::from(values.clone()), layout, 0) else {
        unreachable!();
    };
    let arc_b = arc_a.clone();
    if let Some(slot) = arc_a.get_mut(&[idx]) {
        *slot += delta;
    }
    assert_eq!(arc_b.collect_ord::<Vec<_>>(Order::RowMajor), values);
    assert_eq!(arc_a.get(&[idx]).copied(), Some(values[idx] + delta));

    let Some(mut rc_a) = RcArray::try_new(OwnedBuf::from(values.clone()), layout, 0) else {
        unreachable!();
    };
    let rc_b = rc_a.clone();
    if let Some(slot) = rc_a.get_mut(&[idx]) {
        *slot += delta;
    }
    assert_eq!(rc_b.collect_ord::<Vec<_>>(Order::RowMajor), values);
    assert_eq!(rc_a.get(&[idx]).copied(), Some(values[idx] + delta));
}

#[test]
fn ensure_unique_is_panic_safe_on_old_owner_drop_and_arc_is_send_sync() {
    extern crate alloc;
    use alloc::rc::Rc;
    use alloc::sync::Arc;
    use core::panic::AssertUnwindSafe;
    use core::sync::atomic::{AtomicBool, Ordering};
    use std::panic::catch_unwind;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    struct PanicOnDrop {
        value: i32,
        armed: Arc<AtomicBool>,
    }

    impl Clone for PanicOnDrop {
        fn clone(&self) -> Self {
            Self {
                value: self.value,
                armed: Arc::clone(&self.armed),
            }
        }
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            assert!(!self.armed.swap(false, Ordering::SeqCst), "drop panic");
        }
    }

    assert_send::<ArcArray<OwnedBuf<i32>, StridedLayoutN<2>>>();
    assert_sync::<ArcArray<OwnedBuf<i32>, StridedLayoutN<2>>>();

    let Some(layout) = StridedLayout::try_new(ShapeN::new([2]), StridesN::new([1])) else {
        unreachable!();
    };

    {
        let armed = Arc::new(AtomicBool::new(false));
        let buf = OwnedBuf::from(vec![
            PanicOnDrop {
                value: 10,
                armed: Arc::clone(&armed),
            },
            PanicOnDrop {
                value: 20,
                armed: Arc::clone(&armed),
            },
        ]);
        let Some(mut arr) = RcArray::try_new(buf, layout, 0) else {
            unreachable!();
        };
        let _weak = Rc::downgrade(arr.owner());
        armed.store(true, Ordering::SeqCst);
        assert!(catch_unwind(AssertUnwindSafe(|| arr.ensure_unique())).is_err());
        assert_eq!(arr.get(&[1]).map(|x| x.value), Some(20));
    }

    {
        let armed = Arc::new(AtomicBool::new(false));
        let buf = OwnedBuf::from(vec![
            PanicOnDrop {
                value: 30,
                armed: Arc::clone(&armed),
            },
            PanicOnDrop {
                value: 40,
                armed: Arc::clone(&armed),
            },
        ]);
        let Some(mut arr) = ArcArray::try_new(buf, layout, 0) else {
            unreachable!();
        };
        let _weak = Arc::downgrade(arr.owner());
        armed.store(true, Ordering::SeqCst);
        assert!(catch_unwind(AssertUnwindSafe(|| arr.ensure_unique())).is_err());
        assert_eq!(arr.get(&[1]).map(|x| x.value), Some(40));
    }
}

#[test]
fn shared_arrays_reject_non_unique_layouts() {
    let Some(aliased) = StridedLayout::try_new(ShapeN::new([2, 3]), StridesN::new([0, 1])) else {
        unreachable!();
    };
    assert!(ArcArray::try_new(OwnedBuf::from(vec![1_i32, 2, 3]), aliased, 0).is_none());
    assert!(RcArray::try_new(OwnedBuf::from(vec![1_i32, 2, 3]), aliased, 0).is_none());
}
