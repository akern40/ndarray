#[cfg(feature = "alloc")]
use crate::ShapeDyn;
use crate::{Ranked, Shape, ShapeN};

pub trait IndexSpace: Ranked {
    type Shape: Shape<NDim = Self::NDim>;
    type Index: ?Sized;

    #[must_use]
    fn shape(&self) -> &Self::Shape;

    #[must_use]
    fn contains(&self, index: &Self::Index) -> bool;
}

impl<const N: usize> IndexSpace for ShapeN<N> {
    type Shape = Self;
    type Index = [usize; N];

    fn shape(&self) -> &Self::Shape {
        self
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index
            .iter()
            .zip(self.as_array())
            .all(|(position, len)| *position < *len)
    }
}

#[cfg(feature = "alloc")]
impl IndexSpace for ShapeDyn {
    type Shape = Self;
    type Index = [usize];

    fn shape(&self) -> &Self::Shape {
        self
    }

    fn contains(&self, index: &Self::Index) -> bool {
        index.len() == self.ndim()
            && index
                .iter()
                .zip(self.as_slice())
                .all(|(position, len)| *position < *len)
    }
}
