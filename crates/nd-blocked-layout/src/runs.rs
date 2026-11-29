use nd_layout::{IndexSpace, UnitStrideRuns, UnorderedRuns};

use crate::BlockedLayout;

impl<const N: usize> UnorderedRuns for BlockedLayout<N> {
    type Runs<'a>
        = UnitStrideRuns<N, 2>
    where
        Self: 'a;

    fn unordered_runs(&self) -> Option<Self::Runs<'_>> {
        let shape = self.shape().as_array();
        let block_shape = self.block_shape().as_array();
        let mut virtual_lengths = [[0_usize; 2]; N];
        let mut virtual_strides = [[0_isize; 2]; N];
        for axis in 0..N {
            virtual_lengths[axis] = [block_shape[axis], shape[axis] / block_shape[axis]];
            virtual_strides[axis] = [self.inner_strides()[axis], self.outer_strides()[axis]];
        }
        UnitStrideRuns::from_virtual_axes(virtual_lengths, virtual_strides)
    }
}
