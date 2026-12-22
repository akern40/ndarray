use crate::AffineAxis;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Extent {
    pub min: isize,
    pub max: isize,
}

impl Extent {
    pub const ORIGIN: Self = Self { min: 0, max: 0 };

    pub const FULL: Self = Self {
        min: isize::MIN,
        max: isize::MAX,
    };

    #[must_use]
    pub fn dense(len: usize) -> Option<Self> {
        let max = isize::try_from(len.checked_sub(1)?).ok()?;
        Some(Self { min: 0, max })
    }

    pub fn of_axes<I>(axes: I) -> Option<Self>
    where
        I: IntoIterator<Item = AffineAxis>,
    {
        axes.into_iter().try_fold(Self::ORIGIN, Self::with_axis)
    }

    #[inline]
    #[must_use]
    pub const fn contains(&self, other: &Self) -> bool {
        self.min <= other.min && other.max <= self.max
    }

    #[inline]
    #[must_use]
    pub const fn contains_offset(&self, offset: isize) -> bool {
        self.min <= offset && offset <= self.max
    }

    #[inline]
    #[must_use]
    pub fn shifted(self, translation: isize) -> Option<Self> {
        Some(Self {
            min: self.min.checked_add(translation)?,
            max: self.max.checked_add(translation)?,
        })
    }

    #[inline]
    #[must_use]
    pub fn sum(self, other: Self) -> Option<Self> {
        Some(Self {
            min: self.min.checked_add(other.min)?,
            max: self.max.checked_add(other.max)?,
        })
    }

    #[inline]
    #[must_use]
    pub const fn hull(self, other: Self) -> Self {
        Self {
            min: if self.min < other.min {
                self.min
            } else {
                other.min
            },
            max: if self.max > other.max {
                self.max
            } else {
                other.max
            },
        }
    }

    #[inline]
    #[must_use]
    pub fn with_axis(self, axis: AffineAxis) -> Option<Self> {
        let span = axis.span()?;
        Some(if span >= 0 {
            Self {
                min: self.min,
                max: self.max.checked_add(span)?,
            }
        } else {
            Self {
                min: self.min.checked_add(span)?,
                max: self.max,
            }
        })
    }

    #[inline]
    #[must_use]
    pub fn without_axis(self, axis: AffineAxis) -> Option<Self> {
        let span = axis.span()?;
        Some(if span >= 0 {
            Self {
                min: self.min,
                max: self.max.checked_sub(span)?,
            }
        } else {
            Self {
                min: self.min.checked_sub(span)?,
                max: self.max,
            }
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Run {
    pub offset: isize,
    pub len: usize,
    pub stride: isize,
}

impl Run {
    #[inline]
    #[must_use]
    pub const fn single(offset: isize) -> Self {
        Self {
            offset,
            len: 1,
            stride: 1,
        }
    }

    #[inline]
    #[must_use]
    pub fn extent(&self) -> Option<Extent> {
        let start = Extent {
            min: self.offset,
            max: self.offset,
        };
        let axis = AffineAxis::new(self.len, self.stride);
        (self.len > 0).then(|| start.with_axis(axis).unwrap_or(Extent::FULL))
    }

    #[inline]
    pub fn offsets(self) -> impl Iterator<Item = isize> {
        (0..self.len).scan(self.offset, move |next, _| {
            let offset = *next;
            *next = next.wrapping_add(self.stride);
            Some(offset)
        })
    }

    #[inline]
    #[must_use]
    pub const fn offset_at(self, step: usize) -> isize {
        step.cast_signed()
            .wrapping_mul(self.stride)
            .wrapping_add(self.offset)
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    fn any_extent() -> Extent {
        let extent = Extent {
            min: kani::any(),
            max: kani::any(),
        };
        kani::assume(extent.min <= extent.max);
        extent
    }

    #[kani::proof]
    fn shifted_moves_every_offset_or_reports_overflow() {
        let extent = any_extent();
        let translation: isize = kani::any();
        let offset: isize = kani::any();
        kani::assume(extent.contains_offset(offset));
        match extent.shifted(translation) {
            Some(shifted) => {
                let moved = offset.checked_add(translation);
                assert!(moved.is_some_and(|moved| shifted.contains_offset(moved)));
            }
            None => assert!(
                extent.min.checked_add(translation).is_none()
                    || extent.max.checked_add(translation).is_none()
            ),
        }
    }

    #[kani::proof]
    fn sum_contains_every_pairwise_sum() {
        let outer = any_extent();
        let inner = any_extent();
        let a: isize = kani::any();
        let b: isize = kani::any();
        kani::assume(outer.contains_offset(a) && inner.contains_offset(b));
        if let Some(total) = outer.sum(inner) {
            assert!(a.checked_add(b).is_some_and(|c| total.contains_offset(c)));
        }
    }

    #[kani::proof]
    fn contained_and_shifted_child_stays_in_parent() {
        let parent = any_extent();
        let child = any_extent();
        let translation: isize = kani::any();
        let offset: isize = kani::any();
        kani::assume(child.contains_offset(offset) && child.contains_offset(0));
        if let Some(shifted) = child.shifted(translation)
            && parent.contains(&shifted)
        {
            assert!(parent.contains_offset(translation));
            assert!(parent.contains_offset(translation + offset));
        }
    }

    #[kani::proof]
    fn axis_extent_covers_every_step() {
        let len: usize = kani::any();
        kani::assume((1..=8).contains(&len));
        let stride = isize::from(kani::any::<i8>());
        let index: usize = kani::any();
        kani::assume(index < len);
        let axis = AffineAxis::new(len, stride);
        let extent = Extent::ORIGIN.with_axis(axis);
        assert!(extent.is_some_and(|extent| extent.contains_offset(index.cast_signed() * stride)));
        assert!(extent.and_then(|extent| extent.without_axis(axis)) == Some(Extent::ORIGIN));
    }
}
