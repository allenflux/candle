use crate::{wrap_err, PyTensor};
use candle::{DType, Result, Tensor};
use pyo3::prelude::*;
use pyo3::types::PyModule;

fn computation_dtype(input: &Tensor) -> Result<DType> {
    match input.dtype() {
        DType::F16 | DType::BF16 | DType::F32 => Ok(DType::F32),
        DType::F64 => Ok(DType::F64),
        dtype => candle::bail!("unsupported convolution or pooling dtype {dtype:?}"),
    }
}

fn insert_gaps(input: &Tensor, axis: usize, step: usize) -> Result<Tensor> {
    let length = input.dim(axis)?;
    if step == 1 || length == 1 {
        return Ok(input.clone());
    }
    let mut shape = input.dims().to_vec();
    shape[axis] = (length - 1) * step + 1;
    let indices = Tensor::arange_step(0i64, shape[axis] as i64, step as i64, input.device())?;
    let zeros = Tensor::zeros(shape.as_slice(), input.dtype(), input.device())?;
    zeros.index_add(&indices, &input.contiguous()?, axis)
}

fn crop_or_pad(input: &Tensor, axis: usize, left: isize, right: isize) -> Result<Tensor> {
    let before = left.min(0).unsigned_abs();
    let after = right.min(0).unsigned_abs();
    let remaining = input
        .dim(axis)?
        .checked_sub(before + after)
        .ok_or_else(|| {
            candle::Error::Msg("transposed convolution crops beyond the input".into())
        })?;
    input.narrow(axis, before, remaining)?.pad_with_zeros(
        axis,
        left.max(0) as usize,
        right.max(0) as usize,
    )
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (input, weight, bias, stride, padding, output_padding, groups, dilation))]
fn _device_conv_transpose(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    stride: Vec<usize>,
    padding: Vec<usize>,
    output_padding: Vec<usize>,
    groups: usize,
    dilation: Vec<usize>,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let x = &input.0;
        let w = &weight.0;
        let spatial = stride.len();
        if !(1..=2).contains(&spatial)
            || [padding.len(), output_padding.len(), dilation.len()] != [spatial; 3]
            || x.rank() != spatial + 2
            || w.rank() != spatial + 2
            || groups == 0
            || x.dims()[1] == 0
            || x.dims()[1] != w.dims()[0]
            || !x.dims()[1].is_multiple_of(groups)
            || w.dims()[1] == 0
            || x.dtype() != w.dtype()
            || !x.device().same_device(w.device())
        {
            candle::bail!("invalid transposed convolution inputs");
        }
        let channels = w.dims()[1] * groups;
        if let Some(bias) = bias {
            if bias.dims() != [channels]
                || bias.0.dtype() != x.dtype()
                || !x.device().same_device(bias.0.device())
            {
                candle::bail!("invalid transposed convolution bias");
            }
        }
        let mut output_shape = vec![x.dims()[0], channels];
        for axis in 0..spatial {
            let size = x.dims()[axis + 2];
            let kernel = w.dims()[axis + 2];
            let (s, p, out_p, d) = (
                stride[axis],
                padding[axis],
                output_padding[axis],
                dilation[axis],
            );
            if size == 0 || kernel == 0 || s == 0 || d == 0 || out_p >= s.max(d) {
                candle::bail!("invalid transposed convolution geometry");
            }
            let unpadded = (size - 1) as u128 * s as u128
                + (kernel - 1) as u128 * d as u128
                + out_p as u128
                + 1;
            let length = unpadded
                .checked_sub(2 * p as u128)
                .and_then(|n| usize::try_from(n).ok());
            match length {
                Some(n) if n > 0 => output_shape.push(n),
                _ => candle::bail!("invalid transposed convolution output dimension"),
            }
        }
        if x.dims()[0] == 0 {
            return Tensor::zeros(output_shape.as_slice(), x.dtype(), x.device());
        }

        let dtype = computation_dtype(x)?;
        let x = x.to_dtype(dtype)?;
        let w = w.to_dtype(dtype)?;
        let mut output = if spatial == 1 {
            x.conv_transpose1d(
                &w,
                padding[0],
                output_padding[0],
                stride[0],
                dilation[0],
                groups,
            )?
        } else if stride[0] == stride[1]
            && padding[0] == padding[1]
            && output_padding[0] == output_padding[1]
            && dilation[0] == dilation[1]
        {
            let blocks = x.chunk(groups, 1)?;
            let filters = w.chunk(groups, 0)?;
            let parts = blocks
                .iter()
                .zip(filters.iter())
                .map(|(block, filter)| {
                    block.conv_transpose2d(
                        filter,
                        padding[0],
                        output_padding[0],
                        stride[0],
                        dilation[0],
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&parts, 1)?
        } else {
            let mut expanded = x;
            let mut filter = w;
            for axis in 0..2 {
                expanded = insert_gaps(&expanded, axis + 2, stride[axis])?;
                let kernel = filter.dim(axis + 2)?;
                let span = (kernel - 1) * dilation[axis];
                let left = span as isize - padding[axis] as isize;
                expanded = crop_or_pad(
                    &expanded,
                    axis + 2,
                    left,
                    left + output_padding[axis] as isize,
                )?;
                if kernel > 1 {
                    let indices =
                        Tensor::arange_step(kernel as i64 - 1, -1i64, -1i64, filter.device())?;
                    filter = filter.contiguous()?.index_select(&indices, axis + 2)?;
                }
                filter = insert_gaps(&filter, axis + 2, dilation[axis])?;
            }
            let (c_in, c_out, height, width) = filter.dims4()?;
            let filter = filter
                .reshape((groups, c_in / groups, c_out, height, width))?
                .transpose(1, 2)?
                .reshape((channels, c_in / groups, height, width))?;
            expanded.conv2d(&filter, 0, 1, 1, groups)?
        };
        if let Some(bias) = bias {
            let mut shape = vec![1; spatial + 2];
            shape[1] = channels;
            output = output.broadcast_add(&bias.0.to_dtype(dtype)?.reshape(shape.as_slice())?)?;
        }
        output.to_dtype(input.0.dtype())
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

fn pad_pool(input: &Tensor, padding: [(usize, usize); 2], value: f32) -> Result<Tensor> {
    let mut result = input.clone();
    for (axis, (left, right)) in padding.into_iter().enumerate() {
        let axis = axis + 2;
        if left == 0 && right == 0 {
            continue;
        }
        if value == 0. {
            result = result.pad_with_zeros(axis, left, right)?;
            continue;
        }
        let constant = Tensor::new(value, result.device())?.to_dtype(result.dtype())?;
        let fill = |size| {
            let mut shape = result.dims().to_vec();
            shape[axis] = size;
            constant.broadcast_as(shape)
        };
        let before = (left != 0).then(|| fill(left)).transpose()?;
        let after = (right != 0).then(|| fill(right)).transpose()?;
        let pieces = before
            .iter()
            .chain([&result])
            .chain(after.iter())
            .collect::<Vec<_>>();
        result = Tensor::cat(&pieces, axis)?;
    }
    Ok(result)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (input, kernel, stride, padding, extra, average, count_include_pad, divisor_override))]
fn _device_pool2d(
    input: &PyTensor,
    kernel: (usize, usize),
    stride: (usize, usize),
    padding: (usize, usize),
    extra: (usize, usize),
    average: bool,
    count_include_pad: bool,
    divisor_override: Option<i64>,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        let (_, _, height, width) = input.dims4()?;
        if kernel.0 == 0
            || kernel.1 == 0
            || stride.0 == 0
            || stride.1 == 0
            || divisor_override == Some(0)
        {
            candle::bail!("invalid pooling geometry or divisor");
        }
        let dtype = computation_dtype(input)?;
        let mut x = input.to_dtype(dtype)?;
        if x.layout().start_offset() != 0 {
            x = x.force_contiguous()?;
        }
        let border = [
            (padding.0, padding.0 + extra.0),
            (padding.1, padding.1 + extra.1),
        ];
        let x = pad_pool(&x, border, if average { 0. } else { f32::NEG_INFINITY })?;
        let result = if average {
            let pooled = x.avg_pool2d_with_stride(kernel, stride)?;
            if let Some(divisor) = divisor_override {
                pooled.affine((kernel.0 * kernel.1) as f64 / divisor as f64, 0.)?
            } else if extra != (0, 0) || (!count_include_pad && padding != (0, 0)) {
                let (mask_height, mask_width, border) = if count_include_pad {
                    (
                        height + 2 * padding.0,
                        width + 2 * padding.1,
                        [(0, extra.0), (0, extra.1)],
                    )
                } else {
                    (height, width, border)
                };
                let mask = Tensor::ones((1, 1, mask_height, mask_width), dtype, input.device())?;
                let fraction =
                    pad_pool(&mask, border, 0.)?.avg_pool2d_with_stride(kernel, stride)?;
                pooled.broadcast_div(&fraction)?
            } else {
                pooled
            }
        } else {
            let pooled = x.max_pool2d_with_stride(kernel, stride)?;
            let nan_mask = x.ne(&x)?.max_pool2d_with_stride(kernel, stride)?;
            let nan = Tensor::new(f32::NAN, input.device())?
                .to_dtype(dtype)?
                .broadcast_as(pooled.shape())?;
            nan_mask.where_cond(&nan, &pooled)?
        };
        result.to_dtype(input.dtype())
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_device_conv_transpose, module)?)?;
    module.add_function(wrap_pyfunction!(_device_pool2d, module)?)?;
    Ok(())
}
