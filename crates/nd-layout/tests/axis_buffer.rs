use hegel::TestCase;
use hegel::generators as gs;
#[cfg(feature = "alloc")]
use nd_layout::DynRank;
use nd_layout::{AffineAxis, AffinePlan, AxisBacking, AxisBuffer, ConstRank, Order};

fn draw_axes(tc: &TestCase, max_rank: usize) -> Vec<AffineAxis> {
    let rank = tc.draw(gs::integers::<usize>().max_value(max_rank));
    (0..rank)
        .map(|_| {
            AffineAxis::new(
                tc.draw(gs::integers::<usize>().max_value(3)),
                tc.draw(gs::integers::<isize>().min_value(-6).max_value(6)),
            )
        })
        .collect()
}

fn row_major_offsets(axes: &[AffineAxis]) -> Vec<isize> {
    axes.iter().fold(vec![0], |bases, axis| {
        bases
            .iter()
            .flat_map(|base| {
                (0..axis.len()).map(move |step| base + step.cast_signed() * axis.stride())
            })
            .collect()
    })
}

fn check_buffer<R: AxisBacking>(values: &[usize], capacity: usize) {
    let mut buffer = R::Buffer::<usize>::empty_for(values.len());
    for (index, &value) in values.iter().enumerate() {
        assert_eq!(buffer.try_push(value).is_some(), index < capacity);
    }
    let kept = values.len().min(capacity);
    assert_eq!(Some(buffer.as_ref()), values.get(..kept));

    buffer.keep_first(1);
    assert_eq!(Some(buffer.as_ref()), values.get(..kept.min(1)));
    buffer.keep_first(kept + 1);
    assert_eq!(buffer.as_ref().len(), kept.min(1));

    let filled = R::Buffer::<usize>::try_filled(7, values.len());
    assert_eq!(filled.is_some(), values.len() <= capacity);
    if let Some(filled) = filled {
        assert_eq!(filled.as_ref(), vec![7; values.len()]);
    }
}

fn check_plan<R: AxisBacking>(axes: &[AffineAxis]) {
    let expected = row_major_offsets(axes);
    let ordered = AffinePlan::<R>::normalize_ordered(Order::RowMajor, axes.iter().copied());
    let unordered = AffinePlan::<R>::normalize_unordered(axes.iter().copied());
    let (Some(ordered), Some(unordered)) = (ordered, unordered) else {
        unreachable!()
    };
    assert_eq!(ordered.offsets().collect::<Vec<_>>(), expected);
    assert_eq!(ordered.len(), Some(expected.len()));

    let mut sorted = expected;
    sorted.sort_unstable();
    let mut visited: Vec<_> = unordered.offsets().collect();
    visited.sort_unstable();
    assert_eq!(visited, sorted);

    for plan in [ordered, unordered] {
        let mut stepped = plan.offsets();
        let mut from_runs = plan.fold_runs(Vec::new(), |mut acc, run| {
            acc.extend((0..run.len).map(|step| run.offset_at(step)));
            acc
        });
        assert_eq!(
            plan.offsets().fold(0, |count, _| count + 1),
            from_runs.len()
        );
        let first = stepped.next();
        assert_eq!(first, from_runs.first().copied());
        if first.is_some() {
            from_runs.remove(0);
        }
        let mut rest = Vec::new();
        stepped.for_each(|offset| rest.push(offset));
        assert_eq!(rest, from_runs);
    }
}

#[hegel::test]
fn buffers_keep_pushed_values_up_to_their_capacity(tc: TestCase) {
    let values = tc.draw(gs::vecs(gs::integers::<usize>()).max_size(9));
    check_buffer::<ConstRank<0>>(&values, 0);
    check_buffer::<ConstRank<3>>(&values, 3);
    #[cfg(feature = "alloc")]
    check_buffer::<DynRank>(&values, usize::MAX);
}

#[hegel::test]
fn plans_match_brute_force_for_each_backing(tc: TestCase) {
    let axes = draw_axes(&tc, 6);
    check_plan::<ConstRank<6>>(&axes);
    #[cfg(feature = "alloc")]
    check_plan::<DynRank>(&axes);
}

#[test]
fn unused_buffer_slots_do_not_affect_equality() {
    type Buffer = <ConstRank<3> as AxisBacking>::Buffer<usize>;
    let mut shrunk = Buffer::empty_for(3);
    for value in [1, 2, 3] {
        assert!(shrunk.try_push(value).is_some());
    }
    shrunk.keep_first(1);
    assert_eq!(Some(shrunk), Buffer::try_filled(1, 1));
}
