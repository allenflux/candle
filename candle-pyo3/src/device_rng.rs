use crate::{PyDType, PyTensor};
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[pyfunction]
fn _mps_philox_random(
    _shape: Vec<usize>,
    _dtype: PyDType,
    _seed: u64,
    _offset: u64,
    _normal: bool,
    _py: Python<'_>,
) -> PyResult<PyTensor> {
    #[cfg(not(feature = "metal"))]
    {
        Err(pyo3::exceptions::PyRuntimeError::new_err(
            "Candle was built without Metal random number kernels",
        ))
    }
    #[cfg(feature = "metal")]
    {
        use crate::{accelerator, wrap_err};
        use candle::{op::BackpropOp, DType, Device, MetalError, MetalStorage, Storage, Tensor};

        _py.detach(|| {
            let size = _shape
                .iter()
                .try_fold(1u32, |n, &dimension| {
                    u32::try_from(dimension)
                        .ok()
                        .and_then(|value| n.checked_mul(value))
                })
                .ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("MPS random tensor is too large")
                })?;
            let device = accelerator::device("mps", 0)?;
            let Device::Metal(metal) = &device else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "expected a Metal device",
                ));
            };
            let name = match _dtype.0 {
                DType::F32 => "philox_mps_f32",
                DType::F16 => "philox_mps_f16",
                DType::BF16 => "philox_mps_bf16",
                _ => {
                    return Err(pyo3::exceptions::PyTypeError::new_err(
                        "MPS random tensors require float32, float16 or bfloat16",
                    ));
                }
            };
            if size == 0 {
                return Tensor::zeros(_shape, _dtype.0, &device)
                    .map(PyTensor)
                    .map_err(wrap_err);
            }
            let buffer = metal
                .new_buffer_builder()
                .with_size_for(size as usize, _dtype.0)
                .with_label("mps_philox_random")
                .build()
                .map_err(wrap_err)?;
            let encoder = metal.command_encoder().map_err(wrap_err)?;
            candle_metal_kernels::call_random_philox(
                metal.metal_device(),
                &encoder,
                metal.kernels(),
                name,
                (_seed, _offset),
                size,
                _normal,
                &buffer,
            )
            .map_err(|error| wrap_err(MetalError::from(error).into()))?;
            let storage = Storage::Metal(MetalStorage::new(
                buffer,
                metal.clone(),
                size as usize,
                _dtype.0,
            ));
            Ok(PyTensor(Tensor::from_storage(
                storage,
                _shape,
                BackpropOp::none(),
                false,
            )))
        })
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_mps_philox_random, module)?)?;
    Ok(())
}
