use hegel::generators as gs;
use nd_owned::OwnedBuf;
use nd_storage::{Cursor, CursorStorage, IntoElements, Storage};

#[hegel::test]
fn owned_buf_round_trip_clone_and_cursor_stability(tc: hegel::TestCase) {
    let data: Vec<i32> = tc.draw(gs::vecs(gs::integers()).max_size(32));
    let expected = data.clone();

    let buf = OwnedBuf::from(data);
    assert_eq!(buf.len(), expected.len());
    assert_eq!(buf.is_empty(), expected.is_empty());
    assert_eq!(buf.as_slice(), expected.as_slice());

    let cloned = buf.clone();
    assert_eq!(cloned, buf);

    let cursor = if buf.is_empty() {
        None
    } else {
        Some(unsafe { buf.cursor_at(0) })
    };

    let moved = buf;
    if let Some(c) = cursor {
        let mut collected = Vec::with_capacity(moved.len());
        unsafe {
            c.fold_run(moved.len(), 1, (), |(), &x| {
                collected.push(x);
            });
        }
        assert_eq!(collected, expected);
    }

    let back: Vec<i32> = moved.into();
    assert_eq!(back, expected);

    let elements: Vec<i32> = cloned.into_elements().collect();
    assert_eq!(elements, expected);
}

#[test]
fn owned_buf_handles_empty_zst_and_displace_bounds() {
    let empty: OwnedBuf<u32> = OwnedBuf::default();
    assert!(empty.is_empty());
    assert_eq!(empty.displace(0, 0), Some(0));
    assert_eq!(empty.displace(0, 1), None);
    assert_eq!(empty.cursor_len(), 0);

    let zst = OwnedBuf::from(vec![(); 5]);
    assert_eq!(zst.len(), 5);
    assert_eq!(zst.cursor_len(), 5);
    assert_eq!(zst.displace(4, 1), Some(5));
    assert_eq!(zst.displace(5, 1), None);
    assert_eq!(zst.into_vec().len(), 5);
}
