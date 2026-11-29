use nd_layout::{IndexSpace, ShapeN, UnitStrideRuns, UnorderedRuns};

use crate::BlockedLayout;

impl UnorderedRuns for BlockedLayout<2> {
    type Runs<'a>
        = UnitStrideRuns<4>
    where
        Self: 'a;

    fn unordered_runs(&self) -> Option<Self::Runs<'_>> {
        let shape = self.shape().as_array();
        let block_shape = self.block_shape().as_array();
        let virtual_shape = ShapeN::new([
            block_shape[0],
            shape[0] / block_shape[0],
            block_shape[1],
            shape[1] / block_shape[1],
        ]);
        let virtual_strides = [
            self.inner_strides()[0],
            self.outer_strides()[0],
            self.inner_strides()[1],
            self.outer_strides()[1],
        ];
        UnitStrideRuns::new(virtual_shape, virtual_strides)
    }
}
