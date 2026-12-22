use core::ops::{Bound, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AxisPosition {
    FromStart(usize),
    Signed(isize),
}

impl AxisPosition {
    pub const fn resolve(self, axis_len: usize) -> Option<usize> {
        let position = match self {
            Self::FromStart(position) => position,
            Self::Signed(position) if position < 0 => {
                return axis_len.checked_sub(position.unsigned_abs());
            }
            Self::Signed(position) => position.cast_unsigned(),
        };
        if position <= axis_len {
            Some(position)
        } else {
            None
        }
    }
}

impl From<usize> for AxisPosition {
    fn from(position: usize) -> Self {
        Self::FromStart(position)
    }
}

impl From<isize> for AxisPosition {
    fn from(position: isize) -> Self {
        Self::Signed(position)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AxisRange {
    pub start: AxisPosition,
    pub end: Bound<AxisPosition>,
}

impl AxisRange {
    pub const FULL: Self = Self {
        start: AxisPosition::FromStart(0),
        end: Bound::Unbounded,
    };

    pub fn resolve(self, axis_len: usize) -> Option<Range<usize>> {
        let start = self.start.resolve(axis_len)?;
        let end = match self.end {
            Bound::Unbounded => axis_len,
            Bound::Excluded(end) => end.resolve(axis_len)?,
            Bound::Included(last) => {
                let last = last.resolve(axis_len)?;
                if last < start || last >= axis_len {
                    return None;
                }
                last.checked_add(1)?
            }
        };
        (start <= end).then_some(start..end)
    }
}

impl From<RangeFull> for AxisRange {
    fn from(_range: RangeFull) -> Self {
        Self::FULL
    }
}

impl<T: Into<AxisPosition>> From<Range<T>> for AxisRange {
    fn from(range: Range<T>) -> Self {
        Self {
            start: range.start.into(),
            end: Bound::Excluded(range.end.into()),
        }
    }
}

impl<T: Into<AxisPosition>> From<RangeFrom<T>> for AxisRange {
    fn from(range: RangeFrom<T>) -> Self {
        Self {
            start: range.start.into(),
            end: Bound::Unbounded,
        }
    }
}

impl<T: Into<AxisPosition>> From<RangeTo<T>> for AxisRange {
    fn from(range: RangeTo<T>) -> Self {
        Self {
            end: Bound::Excluded(range.end.into()),
            ..Self::FULL
        }
    }
}

impl<T: Into<AxisPosition>> From<RangeInclusive<T>> for AxisRange {
    fn from(range: RangeInclusive<T>) -> Self {
        let (start, last) = range.into_inner();
        Self {
            start: start.into(),
            end: Bound::Included(last.into()),
        }
    }
}

impl<T: Into<AxisPosition>> From<RangeToInclusive<T>> for AxisRange {
    fn from(range: RangeToInclusive<T>) -> Self {
        Self {
            end: Bound::Included(range.end.into()),
            ..Self::FULL
        }
    }
}
