use crate::{wrap_err, PyDType, PyTensor};
use candle::{Device, Tensor};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::collections::HashMap;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::sync::{LazyLock, Mutex};

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(any(feature = "cuda", feature = "metal"))]
type Devices = LazyLock<Mutex<HashMap<usize, Device>>>;

#[cfg(feature = "cuda")]
static CUDA_DEVICES: Devices = LazyLock::new(|| Mutex::new(HashMap::new()));
#[cfg(feature = "metal")]
static METAL_DEVICES: Devices = LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(any(feature = "cuda", feature = "metal"))]
fn get_device(
    cache: &Devices,
    index: usize,
    create: impl FnOnce(usize) -> candle::Result<Device>,
) -> PyResult<Device> {
    let mut devices = cache
        .lock()
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
    if let Some(device) = devices.get(&index) {
        return Ok(device.clone());
    }
    let device = create(index).map_err(wrap_err)?;
    devices.insert(index, device.clone());
    Ok(device)
}

pub(super) fn device(kind: &str, _index: usize) -> PyResult<Device> {
    match kind {
        "cpu" => Ok(Device::Cpu),
        #[cfg(feature = "cuda")]
        "cuda" => get_device(&CUDA_DEVICES, _index, Device::new_cuda),
        #[cfg(feature = "metal")]
        "mps" | "metal" => get_device(&METAL_DEVICES, _index, Device::new_metal),
        _ => Err(PyRuntimeError::new_err(format!(
            "Candle was not built with a {kind} device backend"
        ))),
    }
}

#[pyfunction]
fn _accelerator_is_built(kind: &str) -> bool {
    match kind {
        "cuda" => cfg!(feature = "cuda"),
        "mps" | "metal" => cfg!(feature = "metal"),
        _ => false,
    }
}

#[pyfunction]
fn _accelerator_device_count(kind: &str) -> usize {
    match kind {
        #[cfg(feature = "cuda")]
        "cuda" => cuda::device_count(),
        #[cfg(feature = "metal")]
        "mps" | "metal" => candle::MetalDevice::device_count(),
        _ => 0,
    }
}

#[pyfunction]
fn _accelerator_synchronize(kind: &str, index: usize, py: Python<'_>) -> PyResult<()> {
    py.detach(|| {
        let device = device(kind, index)?;
        #[cfg(feature = "cuda")]
        if let Device::Cuda(cuda) = &device {
            return cuda::synchronize(cuda);
        }
        device.synchronize().map_err(wrap_err)
    })
}

#[pyfunction]
fn _accelerator_empty_cache(kind: &str, index: usize, py: Python<'_>) -> PyResult<()> {
    py.detach(|| match device(kind, index)? {
        #[cfg(feature = "metal")]
        Device::Metal(metal) => metal.empty_cache().map_err(wrap_err),
        #[cfg(feature = "cuda")]
        Device::Cuda(cuda) => cuda::empty_cache(&cuda),
        _ => Err(PyRuntimeError::new_err(format!(
            "{kind} has no accelerator cache"
        ))),
    })
}

#[pyfunction]
fn _accelerator_move(
    input: &PyTensor,
    kind: &str,
    index: usize,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let device = device(kind, index)?;
        input.0.to_device(&device).map(PyTensor).map_err(wrap_err)
    })
}

#[pyfunction]
fn _accelerator_full(
    shape: Vec<usize>,
    value: f64,
    dtype: PyDType,
    kind: &str,
    index: usize,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let device = device(kind, index)?;
        full(shape, value, dtype, &device)
    })
}

fn full(shape: Vec<usize>, value: f64, dtype: PyDType, device: &Device) -> PyResult<PyTensor> {
    use candle::DType;
    let result = match dtype.0 {
        DType::F64 => Tensor::full(value, shape, device),
        DType::F32 => Tensor::full(value as f32, shape, device),
        DType::F16 => Tensor::full(half::f16::from_f64(value), shape, device),
        DType::BF16 => Tensor::full(half::bf16::from_f64(value), shape, device),
        DType::U8 => Tensor::full(value as u8, shape, device),
        DType::U32 => Tensor::full(value as u32, shape, device),
        DType::I16 => Tensor::full(value as i16, shape, device),
        DType::I32 => Tensor::full(value as i32, shape, device),
        DType::I64 => Tensor::full(value as i64, shape, device),
        other => {
            return Err(PyRuntimeError::new_err(format!(
                "full is unsupported for {other:?}"
            )))
        }
    };
    result.map(PyTensor).map_err(wrap_err)
}

#[pyfunction]
#[pyo3(signature = (input, weight, bias = None, *, padding = [0; 3], padding_after = None, stride = [1; 3], dilation = [1; 3], groups = 1))]
#[expect(
    clippy::too_many_arguments,
    reason = "the binding exposes convolution parameters and the Python token"
)]
fn _conv3d(
    input: &PyTensor,
    weight: &PyTensor,
    bias: Option<&PyTensor>,
    mut padding: [usize; 3],
    padding_after: Option<[usize; 3]>,
    stride: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
    py: Python<'_>,
) -> PyResult<PyTensor> {
    py.detach(|| {
        let mut input = input.0.clone();
        if let Some(padding_after) = padding_after {
            for (axis, (before, after)) in padding.iter_mut().zip(padding_after).enumerate() {
                if *before != after {
                    input = input.pad_with_zeros(axis + 2, *before, after)?;
                    *before = 0;
                }
            }
        }
        let result = input.conv3d(&weight.0, padding, stride, dilation, groups)?;
        let result = match bias {
            Some(bias) => result.broadcast_add(&bias.0.reshape((1, result.dim(1)?, 1, 1, 1))?)?,
            None => result,
        };
        result.contiguous()
    })
    .map(PyTensor)
    .map_err(wrap_err)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_accelerator_is_built, m)?)?;
    m.add_function(wrap_pyfunction!(_accelerator_device_count, m)?)?;
    m.add_function(wrap_pyfunction!(_accelerator_synchronize, m)?)?;
    m.add_function(wrap_pyfunction!(_accelerator_empty_cache, m)?)?;
    m.add_function(wrap_pyfunction!(_accelerator_move, m)?)?;
    m.add_function(wrap_pyfunction!(_accelerator_full, m)?)?;
    m.add_function(wrap_pyfunction!(_conv3d, m)?)?;
    #[cfg(feature = "cuda")]
    cuda::register(m)?;
    Ok(())
}
