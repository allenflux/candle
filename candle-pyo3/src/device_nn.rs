use crate::{wrap_err, PyTensor};
use candle::{DType, Device, Tensor, D};
use pyo3::prelude::*;
use pyo3::types::PyModule;

fn accumulation_dtype(dtype: DType) -> DType {
    match dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

fn scalar(value: f64, dtype: DType, device: &Device) -> candle::Result<Tensor> {
    match dtype {
        DType::F64 => Tensor::new(value, device),
        DType::U8 => Tensor::new(value as u8, device),
        DType::U32 => Tensor::new(value as u32, device),
        DType::I16 => Tensor::new(value as i16, device),
        DType::I32 => Tensor::new(value as i32, device),
        DType::I64 => Tensor::new(value as i64, device),
        _ => Tensor::new(value as f32, device)?.to_dtype(dtype),
    }
}

fn float(dtype: DType) -> bool {
    matches!(dtype, DType::F16 | DType::BF16 | DType::F32 | DType::F64)
}

#[pyfunction]
#[pyo3(signature = (input, dimensions, weight = None, bias = None, *, eps = None, rms = false))]
fn _device_layer_norm(
    input: &PyTensor,
    dimensions: usize,
    weight: Option<&PyTensor>,
    bias: Option<&PyTensor>,
    eps: Option<f64>,
    rms: bool,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        if dimensions == 0 || dimensions > input.rank() || !float(input.dtype()) {
            candle::bail!("invalid normalization dimensions or dtype")
        }
        let prefix = input.rank() - dimensions;
        let normalized_shape = &input.dims()[prefix..];
        for parameter in [weight, bias].into_iter().flatten() {
            if parameter.0.dims() != normalized_shape
                || !parameter.0.device().same_device(input.device())
            {
                candle::bail!("normalization parameters must match the normalized shape and device")
            }
        }
        if input.elem_count() == 0 {
            return input.copy();
        }

        let dtype = accumulation_dtype(input.dtype());
        let eps = eps.unwrap_or(match dtype {
            DType::F64 => f64::EPSILON,
            _ => f32::EPSILON as f64,
        });
        let weight = weight.map(|value| value.0.to_dtype(dtype)).transpose()?;
        let bias = bias.map(|value| value.0.to_dtype(dtype)).transpose()?;
        let x = input.to_dtype(dtype)?;

        let output = if x.device().is_metal() {
            let hidden = normalized_shape.iter().product::<usize>();
            let x = x
                .reshape((input.elem_count() / hidden, hidden))?
                .contiguous()?;
            let weight = match weight {
                Some(weight) => weight.reshape(hidden)?.contiguous()?,
                None => Tensor::ones(hidden, dtype, input.device())?,
            };
            let normalized = if rms {
                candle_nn::ops::rms_norm(&x, &weight, eps as f32)?
            } else {
                let bias = match bias {
                    Some(bias) => bias.reshape(hidden)?.contiguous()?,
                    None => Tensor::zeros(hidden, dtype, input.device())?,
                };
                candle_nn::ops::layer_norm(&x, &weight, &bias, eps as f32)?
            };
            normalized.reshape(input.shape())?
        } else {
            let axes = (prefix..input.rank()).collect::<Vec<_>>();
            let x = if rms {
                x
            } else {
                x.broadcast_sub(&x.mean_keepdim(axes.as_slice())?)?
            };
            let stat = x.sqr()?.mean_keepdim(axes.as_slice())?;
            let mut normalized = x.broadcast_div(&(stat + eps)?.sqrt()?)?;
            if let Some(weight) = weight {
                normalized = normalized.broadcast_mul(&weight)?;
            }
            if let Some(bias) = bias {
                normalized = normalized.broadcast_add(&bias)?;
            }
            normalized
        };
        output.to_dtype(input.dtype())
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

fn repeat_heads(tensor: &Tensor, heads: usize) -> candle::Result<Tensor> {
    let axis = tensor.rank() - 3;
    let count = tensor.dim(axis)?;
    if count == 0 || !heads.is_multiple_of(count) {
        candle::bail!("invalid grouped query attention head counts")
    }
    if heads == count {
        return Ok(tensor.clone());
    }
    let mut expanded = tensor.dims().to_vec();
    expanded.insert(axis + 1, heads / count);
    let mut shape = tensor.dims().to_vec();
    shape[axis] = heads;
    tensor
        .unsqueeze(axis + 1)?
        .broadcast_as(expanded)?
        .reshape(shape)
}

#[pyfunction]
#[pyo3(signature = (query, key, value, attn_mask = None, *, bool_mask = false, dropout_p = 0.0, is_causal = false, scale = None, enable_gqa = false))]
#[expect(
    clippy::too_many_arguments,
    reason = "preserves the attention operator signature"
)]
fn _device_sdpa(
    query: &PyTensor,
    key: &PyTensor,
    value: &PyTensor,
    attn_mask: Option<&PyTensor>,
    bool_mask: bool,
    dropout_p: f32,
    is_causal: bool,
    scale: Option<f64>,
    enable_gqa: bool,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let query = &query.0;
        let key = &key.0;
        let value = &value.0;
        let device = query.device();
        let output_dtype = query.dtype();
        if !float(output_dtype)
            || ![query, key, value].iter().all(|tensor| {
                tensor.rank() >= 2
                    && tensor.dtype() == output_dtype
                    && tensor.device().same_device(device)
            })
        {
            candle::bail!("attention requires floating point inputs of matching dtype and device")
        }
        let head_size = query.dim(D::Minus1)?;
        if head_size != key.dim(D::Minus1)? || key.dim(D::Minus2)? != value.dim(D::Minus2)? {
            candle::bail!("attention query, key and value dimensions are incompatible")
        }
        if !(0. ..=1.).contains(&dropout_p) {
            candle::bail!("dropout probability must be in [0, 1]")
        }

        let (key, value) = if enable_gqa {
            if [query, key, value].iter().any(|tensor| tensor.rank() < 3)
                || key.dim(D::Minus(3))? != value.dim(D::Minus(3))?
            {
                candle::bail!("invalid grouped query attention head counts")
            }
            let heads = query.dim(D::Minus(3))?;
            (repeat_heads(key, heads)?, repeat_heads(value, heads)?)
        } else {
            (key.clone(), value.clone())
        };
        let dtype = accumulation_dtype(output_dtype);
        let scale = scale.unwrap_or_else(|| 1. / (head_size as f64).sqrt());
        let query = query.to_dtype(dtype)?;
        let key = key.to_dtype(dtype)?;
        let value = value.to_dtype(dtype)?;
        let mut scores = (query.broadcast_matmul(&key.t()?)? * scale)?;
        let neg_inf = scalar(f64::NEG_INFINITY, dtype, device)?;
        if is_causal {
            let (rows, cols) = (scores.dim(D::Minus2)?, scores.dim(D::Minus1)?);
            let row_count = u32::try_from(rows).map_err(candle::Error::wrap)?;
            let col_count = u32::try_from(cols).map_err(candle::Error::wrap)?;
            let row = Tensor::arange(0u32, row_count, device)?.reshape((rows, 1))?;
            let col = Tensor::arange(0u32, col_count, device)?.reshape((1, cols))?;
            let allowed = row.broadcast_ge(&col)?.broadcast_as(scores.shape())?;
            scores = allowed.where_cond(&scores, &neg_inf.broadcast_as(scores.shape())?)?;
        }
        if let Some(mask) = attn_mask.map(|mask| &mask.0) {
            if !mask.device().same_device(device)
                || (bool_mask && mask.dtype() != DType::U8)
                || (!bool_mask
                    && !matches!(mask.dtype(), DType::F32)
                    && mask.dtype() != output_dtype)
            {
                candle::bail!(
                    "attention mask must be boolean or floating point on the input device"
                )
            }
            let mask = mask.broadcast_as(scores.shape())?;
            scores = if bool_mask {
                mask.where_cond(&scores, &neg_inf.broadcast_as(scores.shape())?)?
            } else {
                scores.broadcast_add(&mask.to_dtype(dtype)?)?
            };
        }

        // An entirely masked row represents an all-zero attention result.
        let valid = scores
            .broadcast_ne(&neg_inf)?
            .to_dtype(DType::U32)?
            .sum_keepdim(D::Minus1)?
            .gt(0u32)?
            .broadcast_as(scores.shape())?;
        let zeros = scalar(0., dtype, device)?.broadcast_as(scores.shape())?;
        let scores = valid.where_cond(&scores, &zeros)?;
        let probabilities = candle_nn::ops::softmax(&scores, D::Minus1)?;
        let mut probabilities = valid.where_cond(&probabilities, &zeros)?;
        if dropout_p == 1. {
            probabilities = zeros.contiguous()?;
        } else if dropout_p > 0. {
            let random = Tensor::rand(0f32, 1f32, probabilities.shape(), device)?;
            let keep = random.ge(dropout_p)?;
            probabilities = (keep.where_cond(&probabilities, &zeros)? / f64::from(1. - dropout_p))?;
        }
        probabilities
            .broadcast_matmul(&value)?
            .to_dtype(output_dtype)
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

#[pyfunction]
fn _device_embedding(input: &PyTensor, weight: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        let weight = &weight.0;
        let (rows, features) = weight.dims2()?;
        if !matches!(input.dtype(), DType::I32 | DType::I64)
            || !input.device().same_device(weight.device())
        {
            candle::bail!("embedding requires integer indices on the weight device")
        }
        let mut output_shape = input.dims().to_vec();
        output_shape.push(features);
        if input.elem_count() == 0 {
            return Tensor::zeros(output_shape, weight.dtype(), weight.device());
        }
        let ids = input.flatten_all()?.to_dtype(DType::I64)?.contiguous()?;
        let rows = i64::try_from(rows).map_err(candle::Error::wrap)?;
        let low = ids.lt(0i64)?.to_dtype(DType::U32)?.sum_all()?;
        let high = ids.ge(rows)?.to_dtype(DType::U32)?.sum_all()?;
        // Validate only the combined scalar; the indices and rows stay on the device.
        if (low + high)?.to_scalar::<u32>()? != 0 {
            candle::bail!("index out of range in embedding")
        }
        weight.index_select(&ids, 0)?.reshape(output_shape)
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

#[pyfunction]
#[pyo3(signature = (input, op, alpha = 0.0, beta = 0.0))]
fn _device_nn_unary(
    input: &PyTensor,
    op: &str,
    alpha: f64,
    beta: f64,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| match op {
        "gelu_tanh" => input.0.gelu(),
        "sigmoid" => candle_nn::ops::sigmoid(&input.0),
        "hardtanh" => input.0.clamp(alpha, beta),
        "leaky_relu" => candle_nn::ops::leaky_relu(&input.0, alpha),
        "log_softmax" => candle_nn::ops::log_softmax(&input.0, alpha as usize),
        _ => candle::bail!("unknown native neural network unary operation {op:?}"),
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

#[pyfunction]
fn _device_resize_nearest(
    input: &PyTensor,
    size: Vec<usize>,
    ratios: Vec<f64>,
    exact: bool,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        if !(1..=3).contains(&size.len())
            || input.rank() != size.len() + 2
            || ratios.len() != size.len()
            || size.contains(&0)
            || input.dims()[2..].contains(&0)
            || ratios
                .iter()
                .any(|ratio| !ratio.is_finite() || *ratio <= 0.)
        {
            candle::bail!("invalid interpolation input or output dimensions")
        }
        if !exact
            && size.len() == 2
            && ratios
                .iter()
                .zip(input.dims()[2..].iter().zip(size.iter()))
                .all(|(ratio, (from, to))| *ratio == *from as f64 / *to as f64)
        {
            return input.upsample_nearest2d(size[0], size[1]);
        }

        let offset = if exact { 0.5 } else { 0.0 };
        let mut output = input.clone();
        for (i, (len, ratio)) in size.into_iter().zip(ratios).enumerate() {
            let axis = i + 2;
            let source = u32::try_from(output.dim(axis)? - 1).map_err(candle::Error::wrap)?;
            let indices = (0..len)
                .map(|index| (((index as f64 + offset) * ratio) as u32).min(source))
                .collect::<Vec<_>>();
            let ids = Tensor::from_vec(indices, len, input.device())?;
            output = output.contiguous()?.index_select(&ids, axis)?;
        }
        Ok(output)
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

fn cubic_weight(distance: f64) -> f64 {
    let x = distance.abs();
    let coefficient = -0.75;
    if x < 1. {
        ((coefficient + 2.) * x - (coefficient + 3.)) * x * x + 1.
    } else if x < 2. {
        ((coefficient * x - 5. * coefficient) * x + 8. * coefficient) * x - 4. * coefficient
    } else {
        0.
    }
}

fn resize_weighted_axis(
    input: &Tensor,
    dim: usize,
    length: usize,
    ratio: f64,
    align_corners: bool,
    bicubic: bool,
) -> candle::Result<Tensor> {
    let source_len = input.dim(dim)?;
    let max_index = u32::try_from(source_len - 1).map_err(candle::Error::wrap)?;
    let input = input.contiguous()?;
    let mut weight_shape = vec![1; input.rank()];
    weight_shape[dim] = length;
    let offsets: &[i64] = if bicubic { &[-1, 0, 1, 2] } else { &[0, 1] };

    let tap = |offset: i64| {
        let (indices, weights): (Vec<u32>, Vec<f64>) = (0..length)
            .map(|output_index| {
                let x = if align_corners {
                    output_index as f64 * ratio
                } else {
                    (output_index as f64 + 0.5) * ratio - 0.5
                };
                let x = if bicubic { x } else { x.max(0.) };
                let index = x.floor() as i64 + offset;
                let distance = x - index as f64;
                let weight = if bicubic {
                    cubic_weight(distance)
                } else {
                    1. - distance.abs()
                };
                (index.clamp(0, i64::from(max_index)) as u32, weight)
            })
            .unzip();
        let device = input.device();
        let indices = Tensor::from_vec(indices, length, device)?;
        let weights = if input.dtype() == DType::F64 {
            Tensor::from_vec(weights, weight_shape.as_slice(), device)?
        } else {
            let weights = weights.into_iter().map(|weight| weight as f32).collect();
            Tensor::from_vec(weights, weight_shape.as_slice(), device)?
        };
        input.index_select(&indices, dim)?.broadcast_mul(&weights)
    };
    let mut output = tap(offsets[0])?;
    for &offset in &offsets[1..] {
        output = (output + tap(offset)?)?;
    }
    Ok(output)
}

#[pyfunction]
fn _device_resize_weighted(
    input: &PyTensor,
    size: [usize; 2],
    ratios: [f64; 2],
    align_corners: bool,
    bicubic: bool,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        let (batch, channels, height, width) = input.dims4()?;
        if size.contains(&0)
            || height == 0
            || width == 0
            || channels == 0
            || ratios.iter().any(|ratio| !ratio.is_finite() || *ratio < 0.)
            || !float(input.dtype())
        {
            candle::bail!("invalid interpolation dimensions, ratio or dtype")
        }
        if batch == 0 {
            return Tensor::zeros(
                (0, channels, size[0], size[1]),
                input.dtype(),
                input.device(),
            );
        }
        let x = input.to_dtype(accumulation_dtype(input.dtype()))?;
        if !bicubic
            && (align_corners
                || ratios
                    == [
                        height as f64 / size[0] as f64,
                        width as f64 / size[1] as f64,
                    ])
        {
            return x
                .upsample_bilinear2d(size[0], size[1], align_corners)?
                .to_dtype(input.dtype());
        }
        let resized_width =
            resize_weighted_axis(&x, 3, size[1], ratios[1], align_corners, bicubic)?;
        resize_weighted_axis(
            &resized_width,
            2,
            size[0],
            ratios[0],
            align_corners,
            bicubic,
        )?
        .to_dtype(input.dtype())
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

#[pyfunction]
fn _device_constant_pad(
    input: &PyTensor,
    widths: Vec<(isize, isize)>,
    value: f64,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let input = &input.0;
        if widths.len() != input.rank() {
            candle::bail!("padding must match the input rank")
        }
        let mut output = input.clone();
        for (axis, &(left, right)) in widths.iter().enumerate() {
            let before = left.min(0).unsigned_abs();
            let after = right.min(0).unsigned_abs();
            let length = input.dim(axis)?;
            let remaining = length
                .checked_sub(before)
                .and_then(|length| length.checked_sub(after))
                .ok_or_else(|| {
                    candle::Error::Msg("negative padding crops beyond the input".into())
                })?;
            if remaining != length {
                output = output.narrow(axis, before, remaining)?;
            }
        }
        if widths.iter().all(|(left, right)| *left <= 0 && *right <= 0) {
            return output.copy();
        }

        let constant = scalar(value, input.dtype(), input.device())?;
        for (axis, (left, right)) in widths.into_iter().enumerate() {
            let (left, right) = (left.max(0) as usize, right.max(0) as usize);
            if left == 0 && right == 0 {
                continue;
            }
            if value == 0. && !value.is_sign_negative() {
                output = output.pad_with_zeros(axis, left, right)?;
                continue;
            }
            let filled = |size| {
                let mut shape = output.dims().to_vec();
                shape[axis] = size;
                constant.broadcast_as(shape)
            };
            let left = (left != 0).then(|| filled(left)).transpose()?;
            let right = (right != 0).then(|| filled(right)).transpose()?;
            let pieces = left
                .iter()
                .chain([&output])
                .chain(right.iter())
                .collect::<Vec<_>>();
            output = Tensor::cat(&pieces, axis)?;
        }
        Ok(output)
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_device_layer_norm, module)?)?;
    module.add_function(wrap_pyfunction!(_device_sdpa, module)?)?;
    module.add_function(wrap_pyfunction!(_device_embedding, module)?)?;
    module.add_function(wrap_pyfunction!(_device_nn_unary, module)?)?;
    module.add_function(wrap_pyfunction!(_device_resize_nearest, module)?)?;
    module.add_function(wrap_pyfunction!(_device_resize_weighted, module)?)?;
    module.add_function(wrap_pyfunction!(_device_constant_pad, module)?)?;
    Ok(())
}
