//! Headless `wgpu` instance / adapter / device setup.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::error::{CoreError, Result};
use crate::gpu::kernels::Kernels;

/// Upper bound on how long [`GpuContext::wait_for_map`] polls for a map
/// callback still held by another thread after all GPU work has finished.
pub(crate) const MAP_CALLBACK_TIMEOUT: Duration = Duration::from_secs(10);

/// Options for [`GpuContext::new_headless`].
#[derive(Clone, Debug)]
pub struct ContextOptions {
    /// Adapter power preference.
    pub power_preference: wgpu::PowerPreference,
    /// Only accept a software/fallback adapter.
    pub force_fallback_adapter: bool,
    /// Restrict backends. `None` = wgpu defaults, overridable with the
    /// `WGPU_BACKEND` environment variable.
    pub backends: Option<wgpu::Backends>,
    /// Request [`wgpu::Features::TIMESTAMP_QUERY`] when the adapter supports
    /// it (default `false`: no optional features are requested). An adapter
    /// without the feature is not an error; check
    /// [`GpuContext::timestamp_queries`] afterwards.
    pub timestamp_queries: bool,
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            backends: None,
            timestamp_queries: false,
        }
    }
}

/// Holds the device and queue. Device errors that wgpu would otherwise raise
/// as panics through its default uncaptured-error handler are captured into
/// an error slot and surfaced as [`CoreError::Device`].
///
/// Cloning is cheap: clones share the same device, queue and error slot, so
/// several engines can run on one device (wgpu's `Device` and `Queue` are
/// `Clone + Send + Sync`). A device error is then reported by whichever
/// engine checks the slot first.
///
/// Clones also share one set of compiled kernels (shader module, layouts,
/// pipelines), created by the first engine on the device. Some drivers
/// compile a pipeline lazily at its first dispatch, per pipeline object:
/// on WARP (the DX12 software adapter) that took ~33 s for the tiled matmul,
/// and every engine paid it again while engines owned their pipelines.
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    adapter_features: wgpu::Features,
    error_slot: Arc<Mutex<Option<String>>>,
    kernels: Arc<OnceLock<Arc<Kernels>>>,
}

impl GpuContext {
    /// Create a headless compute context. Returns [`CoreError::NoAdapter`]
    /// (never panics) when no adapter is available.
    pub fn new_headless(opts: &ContextOptions) -> Result<Self> {
        if wgpu::Instance::enabled_backend_features().is_empty() {
            return Err(CoreError::NoAdapter(
                "no wgpu backend feature compiled in for this platform".into(),
            ));
        }
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        if let Some(b) = opts.backends {
            desc.backends = b;
        }
        let instance = wgpu::Instance::new(desc);
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: opts.power_preference,
            force_fallback_adapter: opts.force_fallback_adapter,
            compatible_surface: None,
            apply_limit_buckets: false,
        }))
        .map_err(|e| CoreError::NoAdapter(e.to_string()))?;
        let adapter_info = adapter.get_info();
        let adapter_features = adapter.features();
        let mut required_features = wgpu::Features::empty();
        if opts.timestamp_queries && adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY) {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("zephyr-ai-core device"),
            required_features,
            // Request what the adapter supports so ring segments can be large.
            required_limits: adapter.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| CoreError::DeviceRequest(e.to_string()))?;

        let error_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let sink = Arc::clone(&error_slot);
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            let mut slot = sink.lock().unwrap_or_else(|p| p.into_inner());
            // Keep the first error; later ones are usually consequences.
            if slot.is_none() {
                *slot = Some(e.to_string());
            }
        }));

        Ok(Self {
            device,
            queue,
            adapter_info,
            adapter_features,
            error_slot,
            kernels: Arc::new(OnceLock::new()),
        })
    }

    /// Information about the selected adapter.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Features the adapter offers (not all of them are enabled).
    pub fn adapter_features(&self) -> wgpu::Features {
        self.adapter_features
    }

    /// Features enabled on the device.
    pub fn features(&self) -> wgpu::Features {
        self.device.features()
    }

    /// Whether `TIMESTAMP_QUERY` is enabled on this device (requested via
    /// [`ContextOptions::timestamp_queries`] and supported by the adapter).
    pub fn timestamp_queries(&self) -> bool {
        self.device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
    }

    /// Nanoseconds per timestamp tick ([`wgpu::Queue::get_timestamp_period`];
    /// 0 when unsupported).
    pub fn timestamp_period(&self) -> f32 {
        self.queue.get_timestamp_period()
    }

    /// Device limits in effect.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    /// The underlying device (e.g. for reading internal counters).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    /// The device's shared kernels, compiling them on first use, and
    /// whether this call created them (for the caller's creation counter).
    /// Called only from engine initialisation.
    pub(crate) fn kernels_or_init(&self) -> (Arc<Kernels>, bool) {
        let mut created = false;
        let k = self.kernels.get_or_init(|| {
            created = true;
            Arc::new(Kernels::new(&self.device))
        });
        (Arc::clone(k), created)
    }

    /// Take the first captured uncaptured device error, if any.
    pub(crate) fn take_error(&self) -> Result<()> {
        let mut slot = self.error_slot.lock().unwrap_or_else(|p| p.into_inner());
        match slot.take() {
            Some(msg) => Err(CoreError::Device(msg)),
            None => Ok(()),
        }
    }

    /// Non-blocking: process completed work and fire ready callbacks.
    pub(crate) fn poll(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Poll)
            .map_err(|e| CoreError::Map(e.to_string()))?;
        self.take_error()
    }

    /// Block until a buffer-map callback has stored something other than
    /// `pending` in `state`.
    ///
    /// Waiting for the GPU is not enough on a shared device: wgpu-core's
    /// `Device::poll` collects every ready callback, returns from the device
    /// lock, and only then fires them on the polling thread. Another thread's
    /// poll can therefore hold this buffer's callback when our own
    /// `poll(Wait)` returns. Once all work is done, keep polling and yielding
    /// until the callback has run, bounded by [`MAP_CALLBACK_TIMEOUT`].
    /// Allocates nothing.
    pub(crate) fn wait_for_map(
        &self,
        state: &AtomicU8,
        pending: u8,
        fence: Option<wgpu::SubmissionIndex>,
    ) -> Result<()> {
        let is_pending = || state.load(Ordering::Acquire) == pending;
        if !is_pending() {
            return Ok(());
        }
        self.wait(fence)?;
        if !is_pending() {
            return Ok(());
        }
        self.wait(None)?;
        let deadline = Instant::now() + MAP_CALLBACK_TIMEOUT;
        while is_pending() {
            if Instant::now() >= deadline {
                return Err(CoreError::Map(
                    "map callback did not run after the GPU went idle".into(),
                ));
            }
            self.poll()?;
            std::thread::yield_now();
        }
        Ok(())
    }

    /// Block until `index` (or all work, if `None`) has completed.
    pub(crate) fn wait(&self, index: Option<wgpu::SubmissionIndex>) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: index,
                timeout: None,
            })
            .map_err(|e| CoreError::Map(e.to_string()))?;
        self.take_error()
    }
}
