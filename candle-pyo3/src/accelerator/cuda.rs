use super::device;
use crate::{wrap_err, PyDType, PyTensor};
use candle::cuda_backend::cudarc::driver::{
    result::DriverError, sys, CudaContext, CudaEvent, CudaGraph, CudaStream,
};
use candle::{CudaDevice, Device};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::sync::{Arc, OnceLock};

fn driver_error(error: DriverError) -> PyErr {
    PyRuntimeError::new_err(error.to_string())
}

pub(super) fn device_count() -> usize {
    CudaContext::device_count()
        .ok()
        .and_then(|count| usize::try_from(count).ok())
        .unwrap_or(0)
}

fn context(cuda: &CudaDevice) -> Arc<CudaContext> {
    cuda.cuda_stream().context().clone()
}

pub(super) fn synchronize(cuda: &CudaDevice) -> PyResult<()> {
    context(cuda).synchronize().map_err(driver_error)
}

fn default_pool(ctx: &CudaContext) -> PyResult<sys::CUmemoryPool> {
    ctx.bind_to_thread().map_err(driver_error)?;
    let mut pool = std::ptr::null_mut();
    // SAFETY: the CUDA context has bound its device. CUDA initializes the output handle.
    unsafe { sys::cuDeviceGetDefaultMemPool(&mut pool, ctx.cu_device()) }
        .result()
        .map_err(driver_error)?;
    Ok(pool)
}

pub(super) fn empty_cache(cuda: &CudaDevice) -> PyResult<()> {
    let ctx = context(cuda);
    if !ctx.has_async_alloc() {
        // The synchronous Candle allocator frees each last-owned allocation directly.
        return Ok(());
    }
    ctx.synchronize().map_err(driver_error)?;
    // SAFETY: the pool comes from the current CUDA device and remains driver-owned.
    unsafe { sys::cuMemPoolTrimTo(default_pool(&ctx)?, 0) }
        .result()
        .map_err(driver_error)
}

#[pyclass(get_all)]
struct CudaDeviceProperties {
    name: String,
    major: i32,
    minor: i32,
    total_memory: usize,
    multi_processor_count: i32,
    is_integrated: bool,
}

#[pyfunction]
fn _cuda_device_properties(index: usize) -> PyResult<CudaDeviceProperties> {
    let device = device("cuda", index)?;
    let ctx = context(device.as_cuda_device().map_err(wrap_err)?);
    let (major, minor) = ctx.compute_capability().map_err(driver_error)?;
    let multi_processor_count = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .map_err(driver_error)?;
    let is_integrated = ctx
        .attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED)
        .map_err(driver_error)?
        != 0;
    Ok(CudaDeviceProperties {
        name: ctx.name().map_err(driver_error)?,
        major,
        minor,
        total_memory: ctx.total_mem().map_err(driver_error)?,
        multi_processor_count,
        is_integrated,
    })
}

#[pyfunction]
fn _cuda_version() -> (u32, u32) {
    (sys::CUDA_VERSION / 1000, sys::CUDA_VERSION % 1000 / 10)
}

#[pyfunction]
fn _cuda_mem_get_info(index: usize) -> PyResult<(usize, usize)> {
    let device = device("cuda", index)?;
    context(device.as_cuda_device().map_err(wrap_err)?)
        .mem_get_info()
        .map_err(driver_error)
}

#[pyfunction]
fn _cuda_allocator_backend(index: usize) -> PyResult<&'static str> {
    let device = device("cuda", index)?;
    let cuda = device.as_cuda_device().map_err(wrap_err)?;
    Ok(if context(cuda).has_async_alloc() {
        "cudaMallocAsync"
    } else {
        "cudaMalloc"
    })
}

const POOL_COUNTERS: [(sys::CUmemPool_attribute, &str); 4] = [
    (
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_CURRENT,
        "allocated_bytes.all.current",
    ),
    (
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_USED_MEM_HIGH,
        "allocated_bytes.all.peak",
    ),
    (
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT,
        "reserved_bytes.all.current",
    ),
    (
        sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RESERVED_MEM_HIGH,
        "reserved_bytes.all.peak",
    ),
];

#[pyfunction]
fn _cuda_memory_stats(index: usize) -> PyResult<std::collections::BTreeMap<String, u64>> {
    let device = device("cuda", index)?;
    let ctx = context(device.as_cuda_device().map_err(wrap_err)?);
    if !ctx.has_async_alloc() {
        return Err(PyRuntimeError::new_err(
            "the CUDA driver does not expose counters for the synchronous allocator",
        ));
    }
    let pool = default_pool(&ctx)?;
    let mut stats = std::collections::BTreeMap::new();
    for (attribute, key) in POOL_COUNTERS {
        let mut value = 0u64;
        // SAFETY: for these attributes CUDA writes one uint64_t into the output.
        unsafe { sys::cuMemPoolGetAttribute(pool, attribute, (&mut value as *mut u64).cast()) }
            .result()
            .map_err(driver_error)?;
        stats.insert(key.into(), value);
    }
    for period in ["current", "peak"] {
        stats.insert(
            format!("active_bytes.all.{period}"),
            stats[&format!("allocated_bytes.all.{period}")],
        );
    }
    Ok(stats)
}

#[pyfunction]
fn _cuda_reset_peak_memory_stats(index: usize) -> PyResult<()> {
    let device = device("cuda", index)?;
    let ctx = context(device.as_cuda_device().map_err(wrap_err)?);
    if !ctx.has_async_alloc() {
        return Err(PyRuntimeError::new_err(
            "the CUDA driver does not expose peak counters for the synchronous allocator",
        ));
    }
    let pool = default_pool(&ctx)?;
    for (attribute, key) in POOL_COUNTERS {
        if key.ends_with(".peak") {
            let mut zero = 0u64;
            // SAFETY: writing zero to a CUDA memory pool high watermark resets the counter.
            unsafe { sys::cuMemPoolSetAttribute(pool, attribute, (&mut zero as *mut u64).cast()) }
                .result()
                .map_err(driver_error)?;
        }
    }
    Ok(())
}

#[pyclass]
struct CandleCudaStream {
    stream: Arc<CudaStream>,
    device: OnceLock<CudaDevice>,
}

#[pymethods]
impl CandleCudaStream {
    #[getter]
    fn cuda_stream(&self) -> usize {
        self.stream.cu_stream() as usize
    }

    #[getter]
    fn device_index(&self) -> usize {
        self.stream.context().ordinal()
    }

    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.stream.synchronize())
            .map_err(driver_error)
    }

    fn wait_stream(&self, other: &Self) -> PyResult<()> {
        self.stream.join(&other.stream).map_err(driver_error)
    }

    fn wait_event(&self, event: &CandleCudaEvent) -> PyResult<()> {
        self.stream.wait(&event.event).map_err(driver_error)
    }

    fn record_event(&self, enable_timing: bool) -> PyResult<CandleCudaEvent> {
        let flags = if enable_timing {
            sys::CUevent_flags::CU_EVENT_DEFAULT
        } else {
            sys::CUevent_flags::CU_EVENT_DISABLE_TIMING
        };
        let event = self
            .stream
            .record_event(Some(flags))
            .map_err(driver_error)?;
        Ok(CandleCudaEvent { event })
    }

    fn blas_handle(&self) -> PyResult<usize> {
        Ok(*self.candle_device()?.cublas_handle().handle() as usize)
    }

    fn move_tensor(&self, input: &PyTensor, py: Python<'_>) -> PyResult<PyTensor> {
        let device = Device::Cuda(self.candle_device()?.clone());
        py.detach(|| input.0.to_device(&device))
            .map(PyTensor)
            .map_err(wrap_err)
    }

    fn full_tensor(
        &self,
        shape: Vec<usize>,
        value: f64,
        dtype: PyDType,
        py: Python<'_>,
    ) -> PyResult<PyTensor> {
        let device = Device::Cuda(self.candle_device()?.clone());
        py.detach(|| super::full(shape, value, dtype, &device))
    }
}

impl CandleCudaStream {
    fn candle_device(&self) -> PyResult<&CudaDevice> {
        if let Some(device) = self.device.get() {
            return Ok(device);
        }
        let device = CudaDevice::from_stream(self.stream.clone()).map_err(wrap_err)?;
        let _ = self.device.set(device);
        self.device
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("CUDA stream initialization failed"))
    }
}

#[pyfunction]
#[pyo3(signature = (index, priority = None))]
fn _cuda_stream(index: usize, priority: Option<i32>) -> PyResult<CandleCudaStream> {
    let device = device("cuda", index)?;
    let cuda = device.as_cuda_device().map_err(wrap_err)?;
    let ctx = context(cuda);
    let stream = match priority {
        Some(priority) => ctx
            .new_stream_with_priority(priority)
            .map_err(driver_error)?,
        None => ctx.default_stream(),
    };
    Ok(CandleCudaStream {
        stream,
        device: OnceLock::new(),
    })
}

#[pyclass]
struct CandleCudaEvent {
    event: CudaEvent,
}

#[pymethods]
impl CandleCudaEvent {
    fn synchronize(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.event.synchronize()).map_err(driver_error)
    }

    fn query(&self) -> bool {
        self.event.is_complete()
    }

    fn elapsed_time(&self, end: &Self) -> PyResult<f32> {
        self.event.elapsed_ms(&end.event).map_err(driver_error)
    }
}

/// CUDA graph owners are confined to the Python thread that started capture.
#[pyclass(unsendable)]
struct CandleCudaGraph {
    capture: Option<Arc<CudaStream>>,
    graph: Option<(CudaGraph, Arc<CudaContext>)>,
}

#[pymethods]
impl CandleCudaGraph {
    #[new]
    fn new() -> Self {
        Self {
            capture: None,
            graph: None,
        }
    }

    fn capture_begin(&mut self, stream: &CandleCudaStream, mode: &str) -> PyResult<()> {
        if self.capture.is_some() || self.graph.is_some() {
            return Err(PyRuntimeError::new_err(
                "CUDA graph must be reset before starting capture",
            ));
        }
        let mode = match mode {
            "global" => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_GLOBAL,
            "thread_local" => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            "relaxed" => sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED,
            _ => return Err(PyValueError::new_err("unknown CUDA graph capture mode")),
        };
        stream.stream.begin_capture(mode).map_err(driver_error)?;
        self.capture = Some(stream.stream.clone());
        Ok(())
    }

    fn capture_end(&mut self) -> PyResult<()> {
        let stream = self
            .capture
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("CUDA graph capture has not started"))?;
        self.graph = stream
            .end_capture(sys::CUgraphInstantiate_flags(0))
            .map_err(driver_error)?
            .map(|graph| (graph, stream.context().clone()));
        if self.graph.is_none() {
            return Err(PyRuntimeError::new_err("CUDA did not return a graph"));
        }
        Ok(())
    }

    fn replay(&self, stream: &CandleCudaStream) -> PyResult<()> {
        let (graph, context) = self
            .graph
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("CUDA graph has not been captured"))?;
        if !Arc::ptr_eq(context, stream.stream.context()) {
            return Err(PyRuntimeError::new_err(
                "CUDA graph and replay stream belong to different contexts",
            ));
        }
        context.bind_to_thread().map_err(driver_error)?;
        // SAFETY: the live graph and stream refer to the same bound CUDA context.
        // This Python graph owner is confined to the capturing thread.
        unsafe {
            candle::cuda_backend::cudarc::driver::result::graph::launch(
                graph.cu_graph_exec(),
                stream.stream.cu_stream(),
            )
        }
        .map_err(driver_error)
    }

    fn reset(&mut self) -> PyResult<()> {
        if self.capture.is_some() {
            self.capture_end()?;
        }
        self.graph = None;
        Ok(())
    }
}

impl Drop for CandleCudaGraph {
    fn drop(&mut self) {
        if let Some(stream) = self.capture.take() {
            let _ = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        }
    }
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_cuda_version, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_device_properties, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_mem_get_info, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_reset_peak_memory_stats, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_allocator_backend, m)?)?;
    m.add_function(wrap_pyfunction!(_cuda_stream, m)?)?;
    m.add("_CandleCudaGraph", m.py().get_type::<CandleCudaGraph>())?;
    Ok(())
}
