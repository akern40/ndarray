use divan::Bencher;
use nalgebra::Matrix3xX;
use nd_array::{SliceDenseLanes, SliceFixedLanes, SliceStridedLanes, SliceView, SliceViewExt};
use nd_core::{RefLane, RefLanes};
use nd_layout::ShapeN;
use nd_slice_storage::SliceStorage;
use nd_strided_layout::StridedLayout;
use nd_strided_layout::{AffineLanes, ContiguousLanes, PositionalLanes};
use ndarray::{Array2, Axis, ShapeBuilder};

const VECTOR_COUNT: usize = 16_384;
const ELEMENT_COUNT: usize = VECTOR_COUNT * 3;
const DATA_VALUES: [f32; 8] = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5];

fn input_data() -> Vec<f32> {
    (0..ELEMENT_COUNT)
        .map(|index| {
            DATA_VALUES
                .get(index % DATA_VALUES.len())
                .copied()
                .unwrap_or(0.0)
        })
        .collect()
}

fn vector_layout() -> StridedLayout<2> {
    let Some(layout) = StridedLayout::try_new(ShapeN::new([3, VECTOR_COUNT]), [1, 3]) else {
        unreachable!()
    };
    layout
}

fn norm3(vector: &[f32; 3]) -> f32 {
    let x = vector[0];
    let y = vector[1];
    let z = vector[2];
    (x * x + y * y + z * z).sqrt()
}

fn collect_slice_chunks(data: &[f32]) -> Vec<f32> {
    let (vectors, remainder) = data.as_chunks::<3>();
    assert_eq!(remainder.len(), 0);
    vectors.iter().map(norm3).collect()
}

struct Array3Chunks<'data, T> {
    vectors: core::slice::Iter<'data, [T; 3]>,
}

impl<'data, T> Iterator for Array3Chunks<'data, T> {
    type Item = &'data [T; 3];

    fn next(&mut self) -> Option<Self::Item> {
        self.vectors.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.vectors.size_hint()
    }

    fn fold<Acc, G>(self, init: Acc, f: G) -> Acc
    where
        G: FnMut(Acc, Self::Item) -> Acc,
    {
        self.vectors.fold(init, f)
    }
}

fn collect_slice_wrapped_chunks(data: &[f32]) -> Vec<f32> {
    let (vectors, remainder) = data.as_chunks::<3>();
    assert_eq!(remainder.len(), 0);
    let vectors = Array3Chunks {
        vectors: vectors.iter(),
    };
    vectors.map(norm3).collect()
}

fn collect_component_major(data: &[f32]) -> Vec<f32> {
    let (xs, rest) = data.split_at(VECTOR_COUNT);
    let (ys, zs) = rest.split_at(VECTOR_COUNT);
    assert_eq!(zs.len(), VECTOR_COUNT);
    xs.iter()
        .zip(ys.iter())
        .zip(zs.iter())
        .map(|((&x, &y), &z)| (x * x + y * y + z * z).sqrt())
        .collect()
}

fn collect_rewrite_positional(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    (0..VECTOR_COUNT)
        .map(|batch| {
            let Some(&x) = view.get(&[0, batch]) else {
                unreachable!()
            };
            let Some(&y) = view.get(&[1, batch]) else {
                unreachable!()
            };
            let Some(&z) = view.get(&[2, batch]) else {
                unreachable!()
            };
            (x * x + y * y + z * z).sqrt()
        })
        .collect()
}

fn collect_lane_norms<I, Lane>(lanes: I) -> Vec<f32>
where
    I: Iterator<Item = Lane>,
    Lane: RefLane<Elem = f32>,
{
    lanes
        .map(|lane| {
            lane.iter()
                .map(|value| {
                    let value = *value;
                    value * value
                })
                .sum::<f32>()
                .sqrt()
        })
        .collect()
}

fn collect_rewrite_lanes<'a, 'data, P>(
    view: &'a SliceView<'data, f32, StridedLayout<2>>,
    plan: P,
) -> Vec<f32>
where
    'data: 'a,
    P: RefLanes<SliceStorage<'data, f32>, StridedLayout<2>> + 'a,
    P::Lane<'a>: RefLane<Elem = f32>,
{
    let Some(lanes) = view.lanes_with(plan) else {
        unreachable!()
    };
    collect_lane_norms(lanes)
}

fn collect_rewrite_positional_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, PositionalLanes::along(0))
}

fn collect_rewrite_affine_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, AffineLanes::along(0))
}

fn collect_rewrite_contiguous_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, ContiguousLanes::along(0))
}

fn collect_rewrite_dense_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, SliceDenseLanes::along(0))
}

fn collect_rewrite_fixed_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, SliceFixedLanes::<3>::along(0))
}

fn collect_rewrite_adaptive_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> Vec<f32> {
    collect_rewrite_lanes(view, SliceStridedLanes::along(0))
}

fn fold_rewrite_adaptive_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> f32 {
    let Some(lanes) = view.lanes_with(SliceStridedLanes::along(0)) else {
        unreachable!()
    };
    lanes
        .map(|lane| lane.iter().map(|value| value * value).sum::<f32>().sqrt())
        .sum()
}

fn fold_rewrite_dense_lanes(view: &SliceView<'_, f32, StridedLayout<2>>) -> f32 {
    let Some(lanes) = view.lanes_with(SliceDenseLanes::along(0)) else {
        unreachable!()
    };
    lanes
        .map(|lane| lane.iter().map(|value| value * value).sum::<f32>().sqrt())
        .sum()
}

fn collect_ndarray_axis_iter(array: &Array2<f32>) -> Vec<f32> {
    array
        .axis_iter(Axis(1))
        .map(|vector| vector.iter().map(|value| value * value).sum::<f32>().sqrt())
        .collect()
}

fn collect_ndarray_lanes(array: &Array2<f32>) -> Vec<f32> {
    array
        .lanes(Axis(0))
        .into_iter()
        .map(|vector| vector.iter().map(|value| value * value).sum::<f32>().sqrt())
        .collect()
}

fn collect_nalgebra(matrix: &Matrix3xX<f32>) -> Vec<f32> {
    matrix.column_iter().map(|column| column.norm()).collect()
}

fn assert_matches_reference(values: &[f32], reference: &[f32]) {
    assert_eq!(values.len(), reference.len());
    for (value, reference) in values.iter().zip(reference) {
        let tolerance = reference.abs().max(1.0) * f32::EPSILON * 8.0;
        assert!((value - reference).abs() <= tolerance);
    }
}

#[divan::bench]
fn rust_slice_chunks_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    assert_eq!(reference.len(), VECTOR_COUNT);
    let data = divan::black_box(data);

    bencher.bench_local(|| {
        divan::black_box(collect_slice_chunks(&data));
    });
}

#[divan::bench]
fn rust_slice_wrapped_chunks_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    assert_matches_reference(&collect_slice_wrapped_chunks(&data), &reference);
    let data = divan::black_box(data);

    bencher.bench_local(|| {
        divan::black_box(collect_slice_wrapped_chunks(&data));
    });
}

#[divan::bench]
fn rust_slice_component_major_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let values = collect_component_major(&data);
    assert_eq!(values.len(), VECTOR_COUNT);
    let data = divan::black_box(data);

    bencher.bench_local(|| {
        divan::black_box(collect_component_major(&data));
    });
}

#[divan::bench]
fn ndarray_axis_iter_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Ok(array) = Array2::from_shape_vec((3, VECTOR_COUNT).f(), data) else {
        unreachable!()
    };
    assert_matches_reference(&collect_ndarray_axis_iter(&array), &reference);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(collect_ndarray_axis_iter(&array));
    });
}

#[divan::bench]
fn ndarray_lanes_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Ok(array) = Array2::from_shape_vec((3, VECTOR_COUNT).f(), data) else {
        unreachable!()
    };
    assert_matches_reference(&collect_ndarray_lanes(&array), &reference);
    let array = divan::black_box(array);

    bencher.bench_local(|| {
        divan::black_box(collect_ndarray_lanes(&array));
    });
}

#[divan::bench]
fn nalgebra_column_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let matrix = Matrix3xX::<f32>::from_column_slice(&data);
    assert_matches_reference(&collect_nalgebra(&matrix), &reference);
    let matrix = divan::black_box(matrix);

    bencher.bench_local(|| {
        divan::black_box(collect_nalgebra(&matrix));
    });
}

#[divan::bench]
fn rewrite_positional_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_positional(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_positional(&view));
    });
}

#[divan::bench]
fn rewrite_positional_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_positional_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_positional_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_affine_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_affine_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_affine_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_contiguous_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_contiguous_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_contiguous_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_dense_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_dense_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_dense_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_adaptive_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_adaptive_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_adaptive_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_adaptive_lane_norms_fold(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert!(fold_rewrite_adaptive_lanes(&view).is_finite());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(fold_rewrite_adaptive_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_dense_lane_norms_fold(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert!(fold_rewrite_dense_lanes(&view).is_finite());
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(fold_rewrite_dense_lanes(&view));
    });
}

#[divan::bench]
fn rewrite_fixed_lane_norms(bencher: Bencher<'_, '_>) {
    let data = input_data();
    let reference = collect_slice_chunks(&data);
    let Some(view) = SliceView::try_new(&data, vector_layout(), 0) else {
        unreachable!()
    };
    assert_matches_reference(&collect_rewrite_fixed_lanes(&view), &reference);
    let view = divan::black_box(view);

    bencher.bench_local(|| {
        divan::black_box(collect_rewrite_fixed_lanes(&view));
    });
}

fn main() {
    divan::main();
}
