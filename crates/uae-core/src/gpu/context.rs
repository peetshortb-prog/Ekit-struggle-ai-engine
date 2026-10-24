//! Headless `wgpu` instance / adapter / device setup.

use std::sync::{Arc, Mutex};

use crate::error::{CoreError, Result};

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
}

impl Default for ContextOptions {
    fn default() -> Self {
        Self {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            backends: None,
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
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    error_slot: Arc<Mutex<Option<String>>>,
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("uae-core device"),
            required_features: wgpu::Features::empty(),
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
            error_slot,
        })
    }

    /// Information about the selected adapter.
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Device limits in effect.
    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    /// The underlying device (e.g. for reading internal counters).
    pub fn device(&self) -> &wgpu::Device {
        &self.device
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
