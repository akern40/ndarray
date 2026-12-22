use hegel::TestCase;
use hegel::generators as gs;
use nd_layout::{AffineAxis, Extent, Run};

fn small_extent(tc: &TestCase) -> Extent {
    let min = tc.draw(gs::integers::<isize>().min_value(-40).max_value(40));
    let width = tc.draw(gs::integers::<isize>().min_value(0).max_value(40));
    Extent {
        min,
        max: min + width,
    }
}

fn small_axes(tc: &TestCase) -> Vec<AffineAxis> {
    let rank = tc.draw(gs::integers::<usize>().max_value(3));
    (0..rank)
        .map(|_| {
            AffineAxis::new(
                tc.draw(gs::integers::<usize>().min_value(1).max_value(4)),
                tc.draw(gs::integers::<isize>().min_value(-5).max_value(5)),
            )
        })
        .collect()
}

fn axis_offsets(axes: &[AffineAxis]) -> Vec<isize> {
    axes.iter().fold(vec![0], |bases, axis| {
        bases
            .iter()
            .flat_map(|base| {
                (0..axis.len()).map(move |step| base + step.cast_signed() * axis.stride())
            })
            .collect()
    })
}

#[hegel::test]
fn containment_matches_membership(tc: TestCase) {
    let outer = small_extent(&tc);
    let inner = small_extent(&tc);
    let every_offset = (inner.min..=inner.max).all(|offset| outer.contains_offset(offset));
    assert_eq!(outer.contains(&inner), every_offset);
}

#[hegel::test]
fn shifting_moves_membership(tc: TestCase) {
    let extent = small_extent(&tc);
    let translation = tc.draw(gs::integers::<isize>().min_value(-100).max_value(100));
    let probe = tc.draw(gs::integers::<isize>().min_value(-200).max_value(200));
    let shifted = extent.shifted(translation);
    assert_eq!(
        shifted.map(|shifted| shifted.contains_offset(probe + translation)),
        Some(extent.contains_offset(probe))
    );
}

#[hegel::test]
fn arithmetic_agrees_with_wide_integers(tc: TestCase) {
    let a = tc.draw(gs::integers::<isize>());
    let b = tc.draw(gs::integers::<isize>());
    let translation = tc.draw(gs::integers::<isize>());
    let extent = Extent {
        min: a.min(b),
        max: a.max(b),
    };
    let wide = |value: isize| i128::try_from(value).ok();
    let expected = wide(extent.min)
        .zip(wide(extent.max))
        .zip(wide(translation))
        .and_then(|((min, max), shift)| {
            Some(Extent {
                min: isize::try_from(min + shift).ok()?,
                max: isize::try_from(max + shift).ok()?,
            })
        });
    assert_eq!(extent.shifted(translation), expected);
    assert_eq!(
        extent.sum(Extent {
            min: translation,
            max: translation
        }),
        expected
    );
}

#[hegel::test]
fn axis_extent_matches_enumerated_offsets(tc: TestCase) {
    let axes = small_axes(&tc);
    let offsets = axis_offsets(&axes);
    let enumerated = offsets
        .iter()
        .min()
        .zip(offsets.iter().max())
        .map(|(&min, &max)| Extent { min, max });
    assert_eq!(Extent::of_axes(axes.iter().copied()), enumerated);

    if let Some((&last, rest)) = axes.split_last() {
        assert_eq!(
            enumerated.and_then(|extent| extent.without_axis(last)),
            Extent::of_axes(rest.iter().copied())
        );
    }
}

#[test]
fn overflow_and_empty_axes_are_rejected() {
    assert_eq!(AffineAxis::new(0, 1).span(), None);
    assert_eq!(AffineAxis::new(3, isize::MAX).span(), None);
    assert_eq!(AffineAxis::new(usize::MAX, 0).span(), Some(0));
    assert_eq!(
        Extent {
            min: 0,
            max: isize::MAX
        }
        .shifted(1),
        None
    );
    assert_eq!(
        Extent::of_axes([AffineAxis::new(2, isize::MAX), AffineAxis::new(2, 1)]),
        None
    );
}

#[test]
fn single_run_visits_its_offset_once() {
    assert_eq!(
        Run::single(7),
        Run {
            offset: 7,
            len: 1,
            stride: 1
        }
    );
}
