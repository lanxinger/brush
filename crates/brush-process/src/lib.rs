pub mod args_file;
pub mod config;
pub mod message;
pub mod slot;
pub mod train_stream;

#[cfg(not(target_family = "wasm"))]
mod training_metrics;

pub use brush_vfs::DataSource;
pub type ProcessDevice = burn::tensor::Device;

/// The registered compute device, or the one [`burn_init_setup`] would open.
pub fn default_device() -> ProcessDevice {
    try_device()
        .cloned()
        .unwrap_or_else(unregistered_default_device)
}

/// Standard builds use wgpu by default. Set to `auto` (or `metal`) to let `CubeCL`
/// pick instead, which on macOS is its native Metal runtime when the GPU
/// supports Metal 3. With the fork's native-MSL preset, wgpu matched it on a
/// real capture and was faster on small scenes.
pub const RUNTIME_ENV: &str = "BRUSH_RUNTIME";

/// CUDA builds respect `BRUSH_BACKEND=wgpu`. Other builds allow opting
/// into native Metal on macOS via [`RUNTIME_ENV`].
fn unregistered_default_device() -> ProcessDevice {
    if cfg!(feature = "cuda") {
        brush_cube::default_device()
    } else if cfg!(target_os = "macos")
        && cubecl_runtime_requested(std::env::var(RUNTIME_ENV).ok().as_deref())
    {
        burn::cubecl::Device::default().into()
    } else {
        WgpuDevice::default().into()
    }
}

fn cubecl_runtime_requested(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => false,
        Some(value) if value.eq_ignore_ascii_case("wgpu") => false,
        Some(value)
            if value.eq_ignore_ascii_case("auto") || value.eq_ignore_ascii_case("metal") =>
        {
            true
        }
        Some(value) => {
            log::warn!("Ignoring {RUNTIME_ENV}={value:?}; expected `wgpu`, `auto` or `metal`");
            false
        }
    }
}

fn is_wgpu_device(device: &ProcessDevice) -> bool {
    matches!(
        device.as_dispatch(),
        burn::backend::DispatchDevice::Cube(burn::cubecl::Device::Wgpu(_))
    )
}

/// Git-derived identifier for the source used to build Brush.
pub const BUILD_ID: &str = env!("BRUSH_BUILD_ID");

/// Package version with the Git-derived build identifier.
pub const VERSION: &str = env!("BRUSH_VERSION");

#[cfg(not(target_os = "ios"))]
use burn_wgpu::graphics::AutoGraphicsApi;
use burn_wgpu::{RuntimeOptions, WgpuDevice};
use wgpu::{Adapter, Device, Queue};

use std::future::Future;
use std::pin::{Pin, pin};

use anyhow::Error;
use async_fn_stream::{TryStreamEmitter, try_fn_stream};
use brush_render::gaussian_splats::{SplatRenderMode, Splats};
use brush_train::train::{BOUND_PERCENTILE, get_splat_bounds};
use brush_vfs::SendNotWasm;
use tokio_stream::{Stream, StreamExt};

// AutoGraphicsApi has no iOS selection arm and falls back to Vulkan. Apple
// mobile devices only expose Metal, so choose it explicitly on iOS.
#[cfg(target_os = "ios")]
type DefaultGraphicsApi = burn_wgpu::graphics::Metal;
#[cfg(not(target_os = "ios"))]
type DefaultGraphicsApi = AutoGraphicsApi;

fn burn_options() -> RuntimeOptions {
    RuntimeOptions {
        tasks_max: 64,
        memory_config: burn_wgpu::MemoryConfiguration::ExclusivePages,
    }
}

/// Open the compute device.
///
/// Its own device, separate from anything the viewer owns, so training never
/// contends with GUI work on the same queue. wgpu needs an explicit setup so
/// the adapter and limits are chosen before any kernel runs. The native Metal
/// and CUDA runtimes configure themselves on first use.
async fn open_device() -> RegisteredDevice {
    let started = web_time::Instant::now();
    log::info!("GPU initialization started");
    let burn = unregistered_default_device();
    if is_wgpu_device(&burn) {
        let setup = burn_wgpu::init_setup_async::<DefaultGraphicsApi>(
            &WgpuDevice::default(),
            burn_options(),
        )
        .await;
        log::info!(
            "GPU initialized in {:.3}s: {:?}",
            started.elapsed().as_secs_f64(),
            setup.adapter.get_info(),
        );
    } else {
        log::info!(
            "GPU selected in {:.3}s: {:?}",
            started.elapsed().as_secs_f64(),
            burn.as_dispatch(),
        );
    }
    RegisteredDevice { burn, host: None }
}

/// Open the compute device now, rather than waiting for the first thing that
/// needs it. Only worth calling to front-load the cost.
pub async fn burn_init_setup() -> ProcessDevice {
    DEVICE.get_or_init(open_device).await.burn.clone()
}

/// Why a host-provided device could not become Brush's compute device.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum BurnInitDeviceError {
    /// Another, different device was registered first.
    AlreadyInitialized,
    /// Another task is currently opening the compute device.
    InitializationInProgress,
}

impl std::fmt::Display for BurnInitDeviceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::AlreadyInitialized => {
                f.write_str("Brush is already initialized with a different GPU device")
            }
            Self::InitializationInProgress => {
                f.write_str("Brush GPU initialization is already in progress")
            }
        }
    }
}

impl std::error::Error for BurnInitDeviceError {}

/// Register a wgpu setup the host already owns.
///
/// Repeating the call with the same [`Device`] is idempotent. A different
/// device, or a call racing asynchronous initialization, returns an error so a
/// host never mistakes buffers from another device for its own.
pub fn try_burn_init_device(
    adapter: Adapter,
    device: Device,
    queue: Queue,
) -> Result<ProcessDevice, BurnInitDeviceError> {
    if let Some(existing) = DEVICE.get() {
        return registered_host(existing, &device);
    }

    let host_device = device.clone();
    let backend = adapter.get_info().backend;

    let setup = burn_wgpu::WgpuSetup {
        instance: wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle()), // unused... need to fix this in Burn.
        adapter,
        device,
        queue,
        backend,
    };
    let burn: ProcessDevice = burn_wgpu::init_device(setup, burn_options()).into();
    let registered = RegisteredDevice {
        burn: burn.clone(),
        host: Some(host_device.clone()),
    };

    match DEVICE.set(registered) {
        Ok(()) => Ok(burn),
        Err(tokio::sync::SetError::AlreadyInitializedError(_)) => registered_host(
            DEVICE
                .get()
                .expect("an initialized OnceCell must contain its value"),
            &host_device,
        ),
        Err(tokio::sync::SetError::InitializingError(_)) => {
            Err(BurnInitDeviceError::InitializationInProgress)
        }
    }
}

/// Register a host device with first-initializer-wins compatibility.
///
/// Hosts that must guarantee device identity should use
/// [`try_burn_init_device`] and handle a conflicting prior initialization.
pub fn burn_init_device(adapter: Adapter, device: Device, queue: Queue) -> ProcessDevice {
    match try_burn_init_device(adapter, device, queue) {
        Ok(device) => device,
        Err(BurnInitDeviceError::AlreadyInitialized) => DEVICE
            .get()
            .expect("already-initialized device must be registered")
            .burn
            .clone(),
        Err(BurnInitDeviceError::InitializationInProgress) => {
            panic!("Brush GPU initialization is already in progress")
        }
    }
}

use crate::{
    message::ProcessMessage,
    slot::{Slot, SlotSender},
    train_stream::train_stream,
};

pub trait ProcessStream: Stream<Item = Result<ProcessMessage, Error>> + SendNotWasm {}
impl<T> ProcessStream for T where T: Stream<Item = Result<ProcessMessage, Error>> + SendNotWasm {}

pub struct RunningProcess {
    pub stream: Pin<Box<dyn ProcessStream>>,
    pub splat_view: Slot<Splats>,
    /// Device selected at construction. For the legacy lazy [`create_process`]
    /// entry point, a host registered before polling can supersede this hint.
    /// [`create_process_with_device`] always uses this exact device.
    pub device: ProcessDevice,
}

/// Convenience alias for the emitter `try_fn_stream` hands us inside
/// the producer body — `try_fn_stream` itself drives the state
/// machine, so this is just the channel for `emit(msg).await`.
pub(crate) type Emitter = TryStreamEmitter<ProcessMessage, Error>;

use tokio::sync::OnceCell;

struct RegisteredDevice {
    burn: burn::tensor::Device,
    host: Option<Device>,
}

fn host_matches<T: PartialEq>(registered: Option<&T>, requested: &T) -> bool {
    registered.is_some_and(|registered| registered == requested)
}

fn registered_host(
    registered: &RegisteredDevice,
    requested: &Device,
) -> Result<ProcessDevice, BurnInitDeviceError> {
    if host_matches(registered.host.as_ref(), requested) {
        Ok(registered.burn.clone())
    } else {
        Err(BurnInitDeviceError::AlreadyInitialized)
    }
}

/// Free cached GPU memory on the runtime that owns this device.
pub fn device_memory_cleanup(device: &ProcessDevice) {
    device.memory_cleanup();
}

/// Bytes currently reserved by the runtime's memory pool, if it reports them.
/// Retains the `CubeCL` return type for callers of this compatibility helper.
pub fn device_memory_usage(device: &ProcessDevice) -> Option<burn::cubecl::MemoryUsage> {
    device
        .measure_memory()
        .map(|report| report.usage)
        .map(|usage| burn::cubecl::MemoryUsage {
            allocation_count: usage.number_allocs,
            in_use_bytes: usage.bytes_in_use,
            padding_bytes: usage.bytes_padding,
            reserved_bytes: usage.bytes_reserved,
        })
}

static DEVICE: OnceCell<RegisteredDevice> = OnceCell::const_new();

/// The compute device, opening it if this is the first call.
pub async fn device() -> &'static burn::tensor::Device {
    &DEVICE.get_or_init(open_device).await.burn
}

/// The compute device, but only if it is already open. For UI that wants to
/// report on the device without causing it to be created.
pub fn try_device() -> Option<&'static burn::tensor::Device> {
    DEVICE.get().map(|registered| &registered.burn)
}

/// Wait for the compute device, opening the default device if necessary.
///
/// This preserves the former registration entry point while following the
/// current lazy-initialization behavior.
pub async fn wait_for_device() -> ProcessDevice {
    burn_init_setup().await
}

#[cfg(test)]
mod runtime_selection_tests {
    use super::cubecl_runtime_requested;

    #[test]
    fn wgpu_is_the_default_and_auto_or_metal_opt_in() {
        assert!(!cubecl_runtime_requested(None));
        for value in ["", "wgpu", "WGPU", " wgpu ", "vulkan", "cuda"] {
            assert!(!cubecl_runtime_requested(Some(value)), "{value:?}");
        }
        for value in ["auto", "AUTO", " auto ", "metal", "Metal"] {
            assert!(cubecl_runtime_requested(Some(value)), "{value:?}");
        }
    }
}

#[cfg(test)]
mod device_registration_tests {
    use super::host_matches;

    #[test]
    fn host_identity_distinguishes_idempotence_from_conflicts() {
        assert!(host_matches(Some(&7_u8), &7));
        assert!(!host_matches(Some(&7_u8), &8));
        assert!(!host_matches(None, &7));
    }
}

fn is_training_source(vfs: &brush_vfs::BrushVfs, ply_count: usize) -> bool {
    if ply_count == 0 {
        return true;
    }

    // A PLY-only archive remains a viewer source even when it contains
    // ancillary files such as a README. Supported training datasets have both
    // source images and a recognizable camera-metadata file.
    const IMAGE_EXTENSIONS: &[&str] = &[
        "avif", "bmp", "exr", "gif", "jpeg", "jpg", "png", "pnm", "qoi", "tga", "tif", "tiff",
        "webp",
    ];
    let has_images = vfs.iter_files().any(|path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                IMAGE_EXTENSIONS
                    .iter()
                    .any(|candidate| extension.eq_ignore_ascii_case(candidate))
            })
    });
    let has_metadata = vfs.iter_files().any(|path| {
        let extension = path.extension().and_then(|extension| extension.to_str());
        extension.is_some_and(|extension| {
            extension.eq_ignore_ascii_case("json") || extension.eq_ignore_ascii_case("csv")
        }) || path.file_name().is_some_and(|name| {
            name.eq_ignore_ascii_case("cameras.bin") || name.eq_ignore_ascii_case("cameras.txt")
        })
    });

    has_images && has_metadata
}

/// Create a running process from a datasource and args.
///
/// The `config_fn` callback receives the initial config (loaded from
/// args.txt if present, otherwise defaults) and returns the final
/// config to use. This allows the caller to modify or override
/// settings as needed.
pub fn create_process<
    Fun: FnOnce(crate::config::TrainStreamConfig) -> Fut + SendNotWasm + 'static,
    Fut: Future<Output = Option<crate::config::TrainStreamConfig>> + SendNotWasm,
>(
    source: DataSource,
    config_fn: Fun,
) -> RunningProcess {
    let (splat_tx, splat_view) = crate::slot::channel();
    let device_hint = default_device();
    let stream = try_fn_stream(|emitter| async move {
        // Preserve the legacy lazy entry point: a host may register its GPU
        // after constructing the process but before driving the stream. This
        // also completes async default setup before any tensor is allocated.
        let device = device().await;
        run_process(source, config_fn, &emitter, splat_tx, device).await
    });

    RunningProcess {
        stream: Box::pin(stream),
        splat_view,
        device: device_hint,
    }
}

pub fn create_process_with_device<
    Fun: FnOnce(crate::config::TrainStreamConfig) -> Fut + SendNotWasm + 'static,
    Fut: Future<Output = Option<crate::config::TrainStreamConfig>> + SendNotWasm,
>(
    source: DataSource,
    device: ProcessDevice,
    config_fn: Fun,
) -> RunningProcess {
    let (splat_tx, splat_view) = crate::slot::channel();
    let process_device = device.clone();
    let stream = try_fn_stream(|emitter| async move {
        run_process(source, config_fn, &emitter, splat_tx, &process_device).await
    });

    RunningProcess {
        stream: Box::pin(stream),
        splat_view,
        device,
    }
}

async fn run_process<
    Fun: FnOnce(crate::config::TrainStreamConfig) -> Fut + SendNotWasm + 'static,
    Fut: Future<Output = Option<crate::config::TrainStreamConfig>>,
>(
    source: DataSource,
    config_fn: Fun,
    emitter: &Emitter,
    splat_view: SlotSender<Splats>,
    device: &ProcessDevice,
) -> Result<(), Error> {
    log::info!("Starting process with source {source:?}");
    emitter.emit(ProcessMessage::NewProcess).await;

    let vfs = source.clone().into_vfs().await?;
    let vfs_counts = vfs.file_count();

    if vfs_counts == 0 {
        return Err(anyhow::anyhow!("No files found."));
    }

    let ply_count = vfs.files_with_extension("ply").count();

    log::info!(
        "Mounted VFS with {} files. (plys: {})",
        vfs.file_count(),
        ply_count
    );

    let is_training = is_training_source(&vfs, ply_count);

    // Emit source info - just the display name
    let paths: Vec<_> = vfs.file_paths().collect();
    let source_name = if let Some(base_path) = vfs.base_path() {
        base_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(if is_training { "dataset" } else { "file" })
            .to_owned()
    } else if paths.len() == 1 {
        paths[0]
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("input.ply")
            .to_owned()
    } else {
        format!("{} files", paths.len())
    };

    let base_path = vfs.base_path();

    // Load initial config from args.txt via VFS if present
    let initial_config = args_file::load_config_from_vfs(&vfs).await;

    emitter
        .emit(ProcessMessage::StartLoading {
            name: source_name,
            source,
            training: is_training,
            base_path,
        })
        .await;

    if !is_training {
        let mut paths: Vec<_> = vfs.files_with_extension("ply").collect();
        alphanumeric_sort::sort_path_slice(&mut paths);
        let total_frames = paths.len() as u32;

        for (frame, path) in paths.iter().enumerate() {
            log::info!("Loading single ply file");

            let mut splat_stream = pin!(brush_serde::stream_splat_from_ply(
                vfs.reader_at_path(path).await?,
                None,
                true,
            ));

            while let Some(message) = splat_stream.next().await {
                let message = message?;

                let mode = message.meta.render_mode.unwrap_or(SplatRenderMode::Default);
                let splats = message.data.into_splats(device, mode);

                // As loading concatenates splats each time, memory usage tends to accumulate a lot
                // over time. Clear out memory after each step to prevent this buildup.
                device.memory_cleanup();

                // For the first frame of a new file, clear existing frames
                if frame == 0 {
                    splat_view.clear();
                }

                // Capture stats before moving splats
                let num_splats = splats.num_splats();
                let sh_degree = splats.sh_degree();
                let scene_scale = get_splat_bounds(splats.clone(), BOUND_PERCENTILE)
                    .await
                    .median_size();
                splat_view.set(frame, splats);

                emitter
                    .emit(ProcessMessage::SplatsUpdated {
                        up_axis: message.meta.up_axis,
                        frame: frame as u32,
                        total_frames,
                        num_splats,
                        sh_degree,
                        scene_scale,
                    })
                    .await;
            }
        }

        emitter.emit(ProcessMessage::DoneLoading).await;
    } else {
        // Pass initial config (from args.txt or defaults) to the callback.
        // Returning `None` from `config_fn` aborts cleanly without
        // surfacing as an error.
        let base_config = initial_config.unwrap_or_default();
        let Some(config) = config_fn(base_config).await else {
            log::info!("config_fn returned None — aborting before training");
            return Ok(());
        };
        train_stream(vfs, config, emitter, splat_view, device).await?;
    };

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::is_training_source;
    use brush_vfs::BrushVfs;
    use std::path::PathBuf;

    #[test]
    fn ancillary_files_do_not_turn_ply_animations_into_datasets() {
        let vfs = BrushVfs::create_test_vfs(vec![
            PathBuf::from("000.ply"),
            PathBuf::from("001.ply"),
            PathBuf::from("README.txt"),
        ]);
        assert!(!is_training_source(&vfs, 2));
    }

    #[test]
    fn ply_initialization_with_dataset_metadata_still_trains() {
        for paths in [
            vec!["init.ply", "transforms.json", "images/0001.png"],
            vec!["init.ply", "cameras.bin", "images/0001.jpg"],
            vec!["init.ply", "cameras.csv", "images/0001.tif"],
        ] {
            let vfs = BrushVfs::create_test_vfs(paths.into_iter().map(PathBuf::from).collect());
            assert!(is_training_source(&vfs, 1));
        }
    }
}
