//! # ferrum-gpu
//!
//! Portable GPU compute for FerrumLM on top of `wgpu` (Vulkan, Metal or DX12).
//!
//! * [`GpuContext::new`] picks the best **hardware** adapter (discrete before integrated).
//!   Software rasterisers such as llvmpipe are rejected, because FerrumLM's native CPU
//!   kernels beat them. A missing GPU is reported as an error so callers can fall back
//!   to the CPU.
//! * [`GpuContext::matmul`] runs a batched, strided SGEMM on host slices (training path).
//! * [`GpuBuffer`] + [`GpuBatch`] keep tensors resident on the device and record whole
//!   transformer forward passes (GEMV, RMSNorm, RoPE, attention, SwiGLU) in one submission.
//!
//! See `docs/07-gpu-backend.md`.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

mod kv;
mod weights;
pub use kv::KvFormat;
pub use weights::{WeightFormat, QUANT_GROUP};

use wgpu::util::DeviceExt;

/// Errors that make a GPU operation unavailable; callers fall back to the CPU.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuError {
    /// No hardware adapter (or the device could not be created).
    Unavailable(String),
    /// A buffer or dispatch exceeds the device limits.
    TooLarge(String),
    /// The device reported an error (e.g. out of memory) or a readback failed.
    Device(String),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GpuError::Unavailable(m) => write!(f, "GPU unavailable: {m}"),
            GpuError::TooLarge(m) => write!(f, "GPU limit exceeded: {m}"),
            GpuError::Device(m) => write!(f, "GPU device error: {m}"),
        }
    }
}

impl std::error::Error for GpuError {}

/// Shape and layout of a (batched) matrix product `C[b] (+)= op(A[b]) · op(B[b])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulDims {
    /// Number of independent products.
    pub batch: usize,
    /// Rows of `op(A)` and `C`.
    pub m: usize,
    /// Inner dimension.
    pub k: usize,
    /// Columns of `op(B)` and `C`.
    pub n: usize,
    /// `A` is stored `[k, m]` instead of `[m, k]`.
    pub a_trans: bool,
    /// `B` is stored `[n, k]` instead of `[k, n]`.
    pub b_trans: bool,
    /// One `B` shared by every batch element.
    pub b_shared: bool,
    /// Add into `C` instead of overwriting it.
    pub accumulate: bool,
}

impl MatmulDims {
    /// A single (non-batched) product.
    pub fn single(m: usize, k: usize, n: usize, a_trans: bool, b_trans: bool, accumulate: bool) -> Self {
        Self { batch: 1, m, k, n, a_trans, b_trans, b_shared: true, accumulate }
    }

    fn a_len(&self) -> usize {
        self.batch * self.m * self.k
    }

    fn b_len(&self) -> usize {
        if self.b_shared {
            self.k * self.n
        } else {
            self.batch * self.k * self.n
        }
    }

    fn c_len(&self) -> usize {
        self.batch * self.m * self.n
    }

    /// Uniform block for `matmul.wgsl` with element offsets into the bound buffers.
    fn params(&self, a_off: usize, b_off: usize, c_off: usize) -> [u32; 16] {
        let (m, k, n) = (self.m as u32, self.k as u32, self.n as u32);
        let (a_rs, a_cs) = if self.a_trans { (1, m) } else { (k, 1) };
        let (b_rs, b_cs) = if self.b_trans { (1, k) } else { (n, 1) };
        let b_bs = if self.b_shared { 0 } else { k * n };
        [
            m,
            n,
            k,
            self.accumulate as u32,
            a_off as u32,
            a_rs,
            a_cs,
            m * k,
            b_off as u32,
            b_rs,
            b_cs,
            b_bs,
            c_off as u32,
            m * n,
            0,
            0,
        ]
    }

    /// The kernel that computes tiles of 64 rows of this product, its parameters (with the offsets
    /// of `a`, `b` and `c`) and its number of workgroups.
    fn tiled(
        &self,
        (a, b, c): (usize, usize, usize),
        format: WeightFormat,
    ) -> Result<(Kernel, KernelParams, Groups), GpuError> {
        let groups = (self.n.div_ceil(TILE_COLS), self.m.div_ceil(TILE), self.batch);
        if self.batch == 1 && !self.a_trans && !self.b_trans {
            let params = [self.m, self.n, self.k, self.accumulate as usize, a, b, c, 0].map(|v| v as u32);
            return Ok((Kernel::MatmulWeights(format), params8(params), groups));
        }
        if format != WeightFormat::F32 {
            let message = format!("{} weights must be a single non-transposed matrix", format.name());
            return Err(GpuError::TooLarge(message));
        }
        Ok((Kernel::Matmul, self.params(a, b, c), groups))
    }
}

/// Output columns per GEMV workgroup (`CT · 8` in `gemv.wgsl`).
const GEMV_COLS: usize = 32;

/// Rows per workgroup of the few-row product (`RT` in `gemv_rows.wgsl`).
const GEMV_ROWS: usize = 4;

/// Up to how many rows the few-row kernel beats the tiled one for a weight matrix with `n` columns:
/// for a product that has no more, and for those left over after full tiles.
///
/// The few-row kernel takes time for every 4 rows and every column. The tiled one always does the
/// work of 64 rows, and its time grows little with `n` while its few workgroups do not fill the
/// GPU. They are equal at `a + b / n` rows. The smaller the weights, the cheaper it is to read
/// them once per 4 rows. Left-over rows make the GPU do another row of tiles, which costs little
/// for narrow matrices. (Measured with `examples/rows_bench.rs` on the weight shapes of four models.)
fn few_rows_max(format: WeightFormat, n: usize) -> (usize, usize) {
    let (a, b, left_over) = match format {
        WeightFormat::F32 => (4, 12_000, 0),
        WeightFormat::F16 => (8, 14_000, 4),
        WeightFormat::Q8 => (12, 22_000, 8),
        WeightFormat::Q4 | WeightFormat::Q4G16 => (15, 40_000, 8),
    };
    ((a + b / n.max(1)).min(TILE - 1), if n >= 2048 { left_over } else { 0 })
}

/// Output columns per fused decode workgroup (`CT · 8` in `decode.wgsl`).
const FUSED_DECODE_GROUP_COLUMNS: usize = 32;

/// Output rows per tile of a matrix product (`BM` in `matmul.wgsl` and `matmul_weights.wgsl`).
const TILE: usize = 64;

/// Output columns per tile (`BN` in the same).
const TILE_COLS: usize = 128;

/// Grow-only staging buffers reused across host-side matmuls.
#[derive(Default)]
struct HostPool {
    a: Option<wgpu::Buffer>,
    b: Option<wgpu::Buffer>,
    c: Option<wgpu::Buffer>,
    /// Outputs of [`GpuContext::linear_backward`].
    ga: Option<wgpu::Buffer>,
    gb: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
}

/// Compiled compute pipelines.
struct Pipelines {
    /// Tiled, batched SGEMM (`matmul.wgsl`).
    matmul: wgpu::ComputePipeline,
    rms_norm: wgpu::ComputePipeline,
    rope: wgpu::ComputePipeline,
    silu_mul: wgpu::ComputePipeline,
    add_assign: wgpu::ComputePipeline,
    add_bias: wgpu::ComputePipeline,
}

/// The kernels that read weight matrices, compiled for one [`WeightFormat`].
struct WeightPipelines {
    /// Product of many rows (`matmul_weights.wgsl`).
    matmul_weights: wgpu::ComputePipeline,
    /// Single-row product (`gemv.wgsl`).
    gemv: wgpu::ComputePipeline,
    /// Product of a few rows (`gemv_rows.wgsl`).
    gemv_rows: wgpu::ComputePipeline,
    /// Fused decode kernels (`decode.wgsl`).
    norm_qkv_rope: wgpu::ComputePipeline,
    norm_swiglu: wgpu::ComputePipeline,
    /// Embedding gather from a `[d, V]` matrix (`embed.wgsl`).
    embed: wgpu::ComputePipeline,
}

/// The kernels that read or write the KV-cache, compiled for one [`KvFormat`]
/// (`attention.wgsl`, `attention_tile.wgsl`).
struct KvPipelines {
    attention: wgpu::ComputePipeline,
    attention_tile: wgpu::ComputePipeline,
    attention_decode: wgpu::ComputePipeline,
    kv_store: wgpu::ComputePipeline,
}

/// The kernels of `train.wgsl`.
struct TrainPipelines {
    gather_rows: wgpu::ComputePipeline,
    cross_entropy: wgpu::ComputePipeline,
}

/// Largest `d_head` the attention kernel supports (one lane per output dimension).
pub const MAX_ATTENTION_HEAD_DIM: usize = 256;

/// Query tokens per workgroup of the tiled attention kernel.
const ATTENTION_TILE: usize = 64;

/// Whether the attention kernels that load four values at a time take heads of `d_head`
/// values. Their lanes hold 16 groups of 4.
fn narrow_heads(d_head: usize) -> bool {
    d_head <= 64 && d_head.is_multiple_of(4)
}

/// Fewest new tokens for which the tiled kernel, whose cost is that of [`ATTENTION_TILE`]
/// tokens, beats one workgroup per token (`examples/attention_bench.rs`).
const ATTENTION_TILE_MIN_TOKENS: usize = 5;

/// An open GPU device with compiled FerrumLM kernels.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    kernels: Pipelines,
    /// Weight-reading kernels per [`WeightFormat`], compiled on first use.
    weight_kernels: [OnceLock<WeightPipelines>; WeightFormat::ALL.len()],
    /// Attention and `kv_store` per [`KvFormat`], compiled on first use.
    kv_kernels: [OnceLock<KvPipelines>; KvFormat::ALL.len()],
    /// Kernels for training and evaluation, compiled on first use.
    train_kernels: OnceLock<TrainPipelines>,
    pool: Mutex<HostPool>,
    /// First asynchronous device error (validation error, device loss) reported by wgpu.
    /// Once set, the device is treated as unusable and every operation returns it.
    fault: Arc<Mutex<Option<String>>>,
    /// Whether the kernels' workgroup reductions use subgroup operations.
    subgroups: bool,
}

/// A device-resident buffer of `f32` (or `u32`) elements.
pub struct GpuBuffer {
    buf: wgpu::Buffer,
    len: usize,
}

impl GpuBuffer {
    /// Number of 4-byte elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// `true` if the buffer holds no elements.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Allocated size in bytes.
    pub fn bytes(&self) -> u64 {
        self.buf.size()
    }
}

impl fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuContext").field("adapter", &self.info.name).field("backend", &self.info.backend).finish()
    }
}

/// Environment variable that lets a software (CPU) Vulkan adapter such as Mesa's lavapipe
/// count as a GPU. Only for testing the GPU code paths on machines without a GPU (CI): a
/// software adapter is far slower than the CPU backend.
pub const ALLOW_SOFTWARE_GPU_ENV: &str = "FERRUM_ALLOW_SOFTWARE_GPU";

/// `FERRUM_GPU_SUBGROUPS=0` makes the kernels use shared-memory reductions even when the
/// adapter supports subgroups (to compare the two, or to work around a driver bug).
pub const GPU_SUBGROUPS_ENV: &str = "FERRUM_GPU_SUBGROUPS";

fn subgroups_disabled() -> bool {
    std::env::var(GPU_SUBGROUPS_ENV).is_ok_and(|v| v == "0")
}

fn software_gpu_allowed() -> bool {
    std::env::var(ALLOW_SOFTWARE_GPU_ENV).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Preference order for adapter types; `None` means "never use".
fn adapter_score(device_type: wgpu::DeviceType, backend: wgpu::Backend) -> Option<u32> {
    adapter_score_with(device_type, backend, software_gpu_allowed())
}

fn adapter_score_with(device_type: wgpu::DeviceType, backend: wgpu::Backend, allow_software: bool) -> Option<u32> {
    let kind = match device_type {
        wgpu::DeviceType::DiscreteGpu => 30,
        wgpu::DeviceType::IntegratedGpu => 20,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 10,
        wgpu::DeviceType::Cpu if allow_software => 1,
        wgpu::DeviceType::Cpu => return None,
    };
    let backend = match backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 2,
        _ => 0,
    };
    Some(kind + backend)
}

/// The prelude implementing whole-workgroup reductions (`wg_sum`, `wg_max`).
fn reduce_prelude(subgroups: bool) -> &'static str {
    if subgroups {
        include_str!("shaders/reduce_subgroup.wgsl")
    } else {
        include_str!("shaders/reduce.wgsl")
    }
}

/// WGSL sources (label, code) of the weight-reading modules for `format`: the many-row product,
/// the single-row and few-row GEMVs and the fused decode kernels.
fn weight_shader_sources(format: WeightFormat, subgroups: bool) -> [(String, String); 5] {
    let name = format.name();
    let matmul = weights::specialize(include_str!("shaders/matmul_weights.wgsl"), format, "wp");
    let gemv = weights::specialize(include_str!("shaders/gemv.wgsl"), format, "wp");
    let gemv_rows = weights::specialize(include_str!("shaders/gemv_rows.wgsl"), format, "wp");
    let decode_src = format!("{}{}", reduce_prelude(subgroups), include_str!("shaders/decode.wgsl"));
    let decode = weights::specialize(&decode_src, format, "wp");
    let embed = weights::specialize(include_str!("shaders/embed.wgsl"), format, "wp");
    [
        (format!("matmul_weights_{name}"), matmul),
        (format!("gemv_{name}"), gemv),
        (format!("gemv_rows_{name}"), gemv_rows),
        (format!("decode_{name}"), decode),
        (format!("embed_{name}"), embed),
    ]
}

fn compute_pipeline(device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

impl GpuContext {
    /// Opens the best hardware GPU, or reports why none can be used.
    pub fn new() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::PRIMARY));
        let adapter = adapters
            .into_iter()
            .filter_map(|a| {
                let i = a.get_info();
                adapter_score(i.device_type, i.backend).map(|s| (s, a))
            })
            .max_by_key(|(s, _)| *s)
            .map(|(_, a)| a)
            .ok_or_else(|| GpuError::Unavailable("no hardware Vulkan/Metal/DX12 adapter found".into()))?;
        let info = adapter.get_info();
        let limits = adapter.limits();
        let subgroups = adapter.features().contains(wgpu::Features::SUBGROUP) && !subgroups_disabled();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ferrum"),
            required_features: if subgroups { wgpu::Features::SUBGROUP } else { wgpu::Features::empty() },
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Unavailable(format!("{}: {e}", info.name)))?;

        // wgpu's default handlers panic. Record the first error instead: the next operation
        // (normally the readback that ends every GPU step) returns it, and callers fall back
        // to the CPU.
        let fault: Arc<Mutex<Option<String>>> = Arc::default();
        let record = |fault: &Arc<Mutex<Option<String>>>, msg: String| {
            fault.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(msg);
        };
        let f = fault.clone();
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| record(&f, e.to_string())));
        let f = fault.clone();
        device.set_device_lost_callback(move |reason, msg| record(&f, format!("device lost ({reason:?}): {msg}")));

        let tf = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("transformer"),
            source: wgpu::ShaderSource::Wgsl(
                format!("{}{}", reduce_prelude(subgroups), include_str!("shaders/transformer.wgsl")).into(),
            ),
        });
        let matmul = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/matmul.wgsl").into()),
        });
        let pipeline = |entry: &str| compute_pipeline(&device, &tf, entry);
        let kernels = Pipelines {
            matmul: compute_pipeline(&device, &matmul, "main"),
            rms_norm: pipeline("rms_norm"),
            rope: pipeline("rope"),
            silu_mul: pipeline("silu_mul"),
            add_assign: pipeline("add_assign"),
            add_bias: pipeline("add_bias"),
        };
        Ok(Self {
            device,
            queue,
            info,
            limits,
            kernels,
            weight_kernels: Default::default(),
            kv_kernels: Default::default(),
            train_kernels: OnceLock::new(),
            pool: Mutex::new(HostPool::default()),
            fault,
            subgroups,
        })
    }

    /// `Err` once wgpu has reported an asynchronous error (a validation error or a lost
    /// device). The context then stays unusable: every later operation fails the same way.
    pub fn health(&self) -> Result<(), GpuError> {
        match &*self.fault.lock().unwrap_or_else(|e| e.into_inner()) {
            None => Ok(()),
            Some(msg) => Err(GpuError::Device(msg.clone())),
        }
    }

    /// Adapter name, e.g. "NVIDIA GeForce RTX 2050".
    /// Whether the kernels reduce with subgroup operations (adapter support, unless
    /// `FERRUM_GPU_SUBGROUPS=0`) rather than shared-memory trees.
    pub fn uses_subgroups(&self) -> bool {
        self.subgroups
    }

    pub fn adapter_name(&self) -> &str {
        &self.info.name
    }

    /// The weight-reading kernels for `format`, compiling them on first use.
    fn weight_pipelines(&self, format: WeightFormat) -> &WeightPipelines {
        self.weight_kernels[format.index()].get_or_init(|| {
            let module = |label: &str, source: String| {
                self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(label),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            };
            let [matmul, gemv, gemv_rows, decode, embed] =
                weight_shader_sources(format, self.subgroups).map(|(label, source)| module(&label, source));
            WeightPipelines {
                matmul_weights: compute_pipeline(&self.device, &matmul, "matmul_weights"),
                gemv: compute_pipeline(&self.device, &gemv, "gemv"),
                gemv_rows: compute_pipeline(&self.device, &gemv_rows, "gemv_rows"),
                norm_qkv_rope: compute_pipeline(&self.device, &decode, "norm_qkv_rope"),
                norm_swiglu: compute_pipeline(&self.device, &decode, "norm_swiglu"),
                embed: compute_pipeline(&self.device, &embed, "embed"),
            }
        })
    }

    fn train_pipelines(&self) -> &TrainPipelines {
        self.train_kernels.get_or_init(|| {
            let source = format!("{}{}", reduce_prelude(self.subgroups), include_str!("shaders/train.wgsl"));
            let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("train"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            TrainPipelines {
                gather_rows: compute_pipeline(&self.device, &module, "gather_rows"),
                cross_entropy: compute_pipeline(&self.device, &module, "cross_entropy"),
            }
        })
    }

    fn kv_pipelines(&self, format: KvFormat) -> &KvPipelines {
        self.kv_kernels[format.index()].get_or_init(|| {
            let module = |label: &str, source: String| {
                self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&format!("{label}_{}", format.name())),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
            };
            let tile = module("attention_tile", kv::tile_shader_source(format));
            let decode = module("attention_decode", kv::decode_shader_source(format));
            let module = module("attention", kv::shader_source(format, reduce_prelude(self.subgroups)));
            KvPipelines {
                attention: compute_pipeline(&self.device, &module, "attention"),
                attention_tile: compute_pipeline(&self.device, &tile, "attention_tile"),
                attention_decode: compute_pipeline(&self.device, &decode, "attention_decode"),
                kv_store: compute_pipeline(&self.device, &module, "kv_store"),
            }
        })
    }

    /// Human-readable adapter description: name, type and API.
    pub fn description(&self) -> String {
        let subgroups = if self.subgroups { ", subgroups" } else { "" };
        format!("{} ({:?}, {:?}{subgroups})", self.info.name, self.info.device_type, self.info.backend)
    }

    /// Largest storage buffer the device can bind, in bytes.
    pub fn max_buffer_bytes(&self) -> u64 {
        self.limits.max_storage_buffer_binding_size.min(self.limits.max_buffer_size)
    }

    fn check_len(&self, what: &str, floats: usize) -> Result<(), GpuError> {
        let bytes = floats as u64 * 4;
        if bytes > self.max_buffer_bytes() || floats > u32::MAX as usize {
            return Err(GpuError::TooLarge(format!("{what}: {bytes} bytes > {}", self.max_buffer_bytes())));
        }
        Ok(())
    }

    /// Records one matmul dispatch into `encoder`.
    fn encode_matmul(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        dims: &MatmulDims,
        offsets: (usize, usize, usize),
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        c: &wgpu::Buffer,
    ) -> Result<(), GpuError> {
        let (kernel, params, groups) = dims.tiled(offsets, WeightFormat::F32)?;
        let (gx, gy, gz) = checked_groups(self, kernel, groups)?;
        let pipeline = self.pipeline(kernel);
        let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matmul-params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
            ],
        });
        let mut pass =
            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("matmul"), timestamp_writes: None });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(gx, gy, gz);
        Ok(())
    }

    /// Returns `slot`'s buffer, recreating it if it holds fewer than `bytes` bytes.
    fn ensure(
        &self,
        slot: &mut Option<wgpu::Buffer>,
        bytes: u64,
        usage: wgpu::BufferUsages,
        label: &str,
    ) -> Result<wgpu::Buffer, GpuError> {
        let bytes = bytes.max(4);
        if let Some(buf) = slot {
            if buf.size() >= bytes {
                return Ok(buf.clone());
            }
        }
        // Round up to limit re-allocation churn, but never past the device limit.
        let size = bytes.next_power_of_two().min(self.max_buffer_bytes()).max(bytes);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Device(format!("allocating {label} ({size} bytes): {err}")));
        }
        *slot = Some(buf.clone());
        Ok(buf)
    }

    /// Batched, strided SGEMM on host slices: uploads `a`/`b` (and `c` when accumulating),
    /// runs the tiled kernel and reads `c` back. All batch elements are contiguous.
    pub fn matmul(&self, dims: &MatmulDims, a: &[f32], b: &[f32], c: &mut [f32]) -> Result<(), GpuError> {
        let (a_len, b_len, c_len) = (dims.a_len(), dims.b_len(), dims.c_len());
        assert!(a.len() >= a_len && b.len() >= b_len && c.len() >= c_len, "matmul: slices shorter than dims");
        if c_len == 0 {
            return Ok(());
        }
        if dims.k == 0 {
            if !dims.accumulate {
                c[..c_len].fill(0.0);
            }
            return Ok(());
        }
        self.health()?;
        self.check_len("A", a_len)?;
        self.check_len("B", b_len)?;
        self.check_len("C", c_len)?;

        use wgpu::BufferUsages as U;
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let ab = self.ensure(&mut pool.a, a_len as u64 * 4, U::STORAGE | U::COPY_DST, "matmul-a")?;
        let bb = self.ensure(&mut pool.b, b_len as u64 * 4, U::STORAGE | U::COPY_DST, "matmul-b")?;
        let cb = self.ensure(&mut pool.c, c_len as u64 * 4, U::STORAGE | U::COPY_DST | U::COPY_SRC, "matmul-c")?;
        let sb = self.ensure(&mut pool.staging, c_len as u64 * 4, U::MAP_READ | U::COPY_DST, "matmul-staging")?;

        self.queue.write_buffer(&ab, 0, bytemuck::cast_slice(&a[..a_len]));
        self.queue.write_buffer(&bb, 0, bytemuck::cast_slice(&b[..b_len]));
        if dims.accumulate {
            self.queue.write_buffer(&cb, 0, bytemuck::cast_slice(&c[..c_len]));
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("matmul") });
        self.encode_matmul(&mut encoder, dims, (0, 0, 0), &ab, &bb, &cb)?;
        encoder.copy_buffer_to_buffer(&cb, 0, &sb, 0, c_len as u64 * 4);
        self.queue.submit([encoder.finish()]);
        self.read_staging(&sb, &mut [&mut c[..c_len]]).inspect_err(|_| pool.staging = None)?;
        self.health()
    }

    /// Both gradients of a linear layer `C[rows, n] = A[rows, k] · B[k, n]` in one
    /// submission: `ga = G · Bᵀ` (`[rows, k]`) and `gb = Aᵀ · G` (`[k, n]`), for whichever of
    /// the two is requested. `G` is uploaded once and both results come back in one
    /// readback, where two [`GpuContext::matmul`] calls would upload `G` twice and wait for
    /// the GPU twice.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_backward(
        &self,
        rows: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
        g: &[f32],
        mut ga: Option<&mut [f32]>,
        mut gb: Option<&mut [f32]>,
    ) -> Result<(), GpuError> {
        let (a_len, b_len, g_len) = (rows * k, k * n, rows * n);
        assert!(g.len() >= g_len, "linear_backward: gradient shorter than rows x n");
        let ga_len = if ga.is_some() { a_len } else { 0 };
        let gb_len = if gb.is_some() { b_len } else { 0 };
        if ga_len + gb_len == 0 {
            return Ok(());
        }
        if n == 0 {
            // Empty contraction: both gradients are zero.
            ga.iter_mut().for_each(|s| s[..a_len].fill(0.0));
            gb.iter_mut().for_each(|s| s[..b_len].fill(0.0));
            return Ok(());
        }
        self.health()?;
        self.check_len("G", g_len)?;
        self.check_len("gradient outputs", ga_len + gb_len)?;
        if ga.is_some() {
            assert!(
                b.len() >= b_len && ga.as_ref().is_some_and(|s| s.len() >= a_len),
                "linear_backward: short B or ga"
            );
            self.check_len("B", b_len)?;
        }
        if gb.is_some() {
            assert!(
                a.len() >= a_len && gb.as_ref().is_some_and(|s| s.len() >= b_len),
                "linear_backward: short A or gb"
            );
            self.check_len("A", a_len)?;
        }

        use wgpu::BufferUsages as U;
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let gbuf = self.ensure(&mut pool.c, g_len as u64 * 4, U::STORAGE | U::COPY_DST | U::COPY_SRC, "matmul-c")?;
        let out_usage = U::STORAGE | U::COPY_SRC;
        let staging_bytes = (ga_len + gb_len) as u64 * 4;
        let sb = self.ensure(&mut pool.staging, staging_bytes, U::MAP_READ | U::COPY_DST, "matmul-staging")?;
        self.queue.write_buffer(&gbuf, 0, bytemuck::cast_slice(&g[..g_len]));
        let mut encoder =
            self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("linear-bwd") });
        if ga.is_some() {
            let bb = self.ensure(&mut pool.b, b_len as u64 * 4, U::STORAGE | U::COPY_DST, "matmul-b")?;
            let out = self.ensure(&mut pool.ga, a_len as u64 * 4, out_usage, "linear-bwd-ga")?;
            self.queue.write_buffer(&bb, 0, bytemuck::cast_slice(&b[..b_len]));
            let dims = MatmulDims::single(rows, n, k, false, true, false);
            self.encode_matmul(&mut encoder, &dims, (0, 0, 0), &gbuf, &bb, &out)?;
            encoder.copy_buffer_to_buffer(&out, 0, &sb, 0, a_len as u64 * 4);
        }
        if gb.is_some() {
            let ab = self.ensure(&mut pool.a, a_len as u64 * 4, U::STORAGE | U::COPY_DST, "matmul-a")?;
            let out = self.ensure(&mut pool.gb, b_len as u64 * 4, out_usage, "linear-bwd-gb")?;
            self.queue.write_buffer(&ab, 0, bytemuck::cast_slice(&a[..a_len]));
            let dims = MatmulDims::single(k, rows, n, true, false, false);
            self.encode_matmul(&mut encoder, &dims, (0, 0, 0), &ab, &gbuf, &out)?;
            encoder.copy_buffer_to_buffer(&out, 0, &sb, ga_len as u64 * 4, b_len as u64 * 4);
        }
        self.queue.submit([encoder.finish()]);
        let (ga, gb) = (ga.map(|s| &mut s[..a_len]), gb.map(|s| &mut s[..b_len]));
        let mut outs: Vec<&mut [f32]> = ga.into_iter().chain(gb).collect();
        self.read_staging(&sb, &mut outs).inspect_err(|_| pool.staging = None)?;
        self.health()
    }

    // ----- device-resident buffers -----------------------------------------------------------

    fn create(&self, len: usize, label: &str) -> Result<wgpu::Buffer, GpuError> {
        self.health()?;
        self.check_len(label, len)?;
        use wgpu::BufferUsages as U;
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (len.max(1) * 4) as u64,
            usage: U::STORAGE | U::COPY_SRC | U::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            return Err(GpuError::Device(format!("allocating {label} ({len} floats): {err}")));
        }
        Ok(buf)
    }

    /// A zero-initialised device buffer of `len` elements.
    pub fn zeros(&self, len: usize, label: &str) -> Result<GpuBuffer, GpuError> {
        Ok(GpuBuffer { buf: self.create(len, label)?, len })
    }

    /// Uploads `data` into a new device buffer.
    pub fn upload(&self, data: &[f32], label: &str) -> Result<GpuBuffer, GpuError> {
        let b = self.zeros(data.len(), label)?;
        self.write(&b, 0, data);
        Ok(b)
    }

    /// Uploads `data` rounded to f16 and packed two per 32-bit word (element `i` is the low
    /// half of word `i / 2` when `i` is even, the high half otherwise). The buffer's `len()`
    /// counts words; offsets passed to the kernels with [`WeightFormat::F16`] count halves.
    pub fn upload_f16(&self, data: &[f32], label: &str) -> Result<GpuBuffer, GpuError> {
        let words: Vec<u32> = data
            .chunks(2)
            .map(|pair| {
                let lo = half::f16::from_f32(pair[0]).to_bits() as u32;
                let hi = pair.get(1).map_or(0, |&v| half::f16::from_f32(v).to_bits() as u32);
                lo | (hi << 16)
            })
            .collect();
        let b = self.zeros(words.len(), label)?;
        self.write_u32(&b, 0, &words);
        Ok(b)
    }

    /// Uploads raw 32-bit words, e.g. matrices encoded with [`WeightFormat::encode`].
    pub fn upload_u32(&self, data: &[u32], label: &str) -> Result<GpuBuffer, GpuError> {
        let b = self.zeros(data.len(), label)?;
        // `write_buffer` stages its whole argument until the next submission completes. For
        // a model's weights (gigabytes) that doubles their footprint while they load, and can
        // exhaust device memory, so large uploads go in pieces, each finished before the next.
        const PIECE_WORDS: usize = 16 << 20; // 64 MiB
        for (i, piece) in data.chunks(PIECE_WORDS).enumerate() {
            self.write_u32(&b, i * PIECE_WORDS, piece);
            if data.len() > PIECE_WORDS {
                self.queue.submit([]);
                self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| GpuError::Device(e.to_string()))?;
            }
        }
        Ok(b)
    }

    /// Waits until the device has finished all work, so that the memory of buffers dropped before is
    /// free again.
    pub fn reclaim(&self) {
        self.queue.submit([]);
        // An error here reappears in the next operation.
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Overwrites elements `offset..offset + data.len()` of `buf`.
    pub fn write(&self, buf: &GpuBuffer, offset: usize, data: &[f32]) {
        assert!(offset + data.len() <= buf.len, "write past the end of a GPU buffer");
        self.queue.write_buffer(&buf.buf, (offset * 4) as u64, bytemuck::cast_slice(data));
    }

    /// Overwrites elements `offset..` of `buf` with `u32` values (e.g. token ids).
    pub fn write_u32(&self, buf: &GpuBuffer, offset: usize, data: &[u32]) {
        assert!(offset + data.len() <= buf.len, "write past the end of a GPU buffer");
        self.queue.write_buffer(&buf.buf, (offset * 4) as u64, bytemuck::cast_slice(data));
    }

    /// Copies `len` elements from `src` to `dst` within `buf`, for each `(src, dst)` of `moves` in
    /// order, after the work submitted so far. WebGPU does not copy from a buffer to itself, so
    /// each goes through `scratch`, which holds at least `len`.
    pub fn copy_within(
        &self,
        buf: &GpuBuffer,
        scratch: &GpuBuffer,
        len: usize,
        moves: impl IntoIterator<Item = (usize, usize)>,
    ) {
        if len == 0 {
            return;
        }
        assert!(len <= scratch.len, "the scratch buffer is too small");
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy") });
        let bytes = |n: usize| n as u64 * 4;
        for (src, dst) in moves {
            assert!(src.max(dst) + len <= buf.len, "copy past the end of a GPU buffer");
            encoder.copy_buffer_to_buffer(&buf.buf, bytes(src), &scratch.buf, 0, bytes(len));
            encoder.copy_buffer_to_buffer(&scratch.buf, 0, &buf.buf, bytes(dst), bytes(len));
        }
        self.queue.submit([encoder.finish()]);
    }

    /// Waits for queued work and copies elements `offset..offset + out.len()` into `out`.
    ///
    /// Also returns any asynchronous error raised by work submitted before it (see
    /// [`GpuContext::health`]), so a step that ends in a readback never yields bad data.
    pub fn read(&self, buf: &GpuBuffer, offset: usize, out: &mut [f32]) -> Result<(), GpuError> {
        assert!(offset + out.len() <= buf.len, "read past the end of a GPU buffer");
        self.health()?;
        if out.is_empty() {
            return Ok(());
        }
        let bytes = out.len() as u64 * 4;
        let mut pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        let staging = self.ensure(
            &mut pool.staging,
            bytes,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            "staging",
        )?;
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read") });
        encoder.copy_buffer_to_buffer(&buf.buf, (offset * 4) as u64, &staging, 0, bytes);
        self.queue.submit([encoder.finish()]);
        self.read_staging(&staging, &mut [out]).inspect_err(|_| pool.staging = None)?;
        self.health()
    }

    /// Starts recording a batch of kernels.
    pub fn batch(&self) -> GpuBatch<'_> {
        GpuBatch {
            ctx: self,
            encoder: self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("batch") }),
        }
    }

    /// Maps `staging`, copies its contents into `outs`, one after the other, and unmaps it.
    ///
    /// On failure the buffer may be left mapped or with a map pending, so it is destroyed;
    /// callers must then drop it from their pool so the next read allocates a fresh one.
    fn read_staging(&self, staging: &wgpu::Buffer, outs: &mut [&mut [f32]]) -> Result<(), GpuError> {
        let bytes = outs.iter().map(|out| out.len() as u64 * 4).sum();
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..bytes, move |r| {
            let _ = tx.send(r);
        });
        let copied = (|| {
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| GpuError::Device(format!("poll: {e}")))?;
            rx.recv()
                .map_err(|e| GpuError::Device(format!("map callback dropped: {e}")))?
                .map_err(|e| GpuError::Device(format!("map: {e}")))?;
            let view =
                staging.get_mapped_range(0..bytes).map_err(|e| GpuError::Device(format!("mapped range: {e}")))?;
            let mut rest: &[f32] = bytemuck::cast_slice(&view);
            for out in outs {
                let (part, after) = rest.split_at(out.len());
                out.copy_from_slice(part);
                rest = after;
            }
            Ok(())
        })();
        match copied {
            Ok(()) => staging.unmap(),
            Err(_) => staging.destroy(),
        }
        copied
    }
}

// ---------------------------------------------------------------------------------------------
// Kernel recording
// ---------------------------------------------------------------------------------------------

/// A compute kernel of this crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Tiled, batched SGEMM with transposes.
    Matmul,
    /// Product of many rows with the weights in the given format.
    MatmulWeights(WeightFormat),
    /// Single-row matrix product with the weights in the given format.
    Gemv(WeightFormat),
    /// Product of a few rows with the weights in the given format.
    GemvRows(WeightFormat),
    /// Row-wise RMSNorm.
    RmsNorm,
    /// Rotary position embedding (in place).
    Rope,
    /// Causal GQA over a KV-cache in the given format.
    Attention(KvFormat),
    /// The same for several tokens at once, 64 of them sharing each key and value read.
    AttentionTile(KvFormat),
    /// [`Kernel::Attention`] for heads of at most 64 values, a multiple of 4.
    AttentionDecode(KvFormat),
    /// New f32 key and value rows into a KV-cache in the given format.
    KvStore(KvFormat),
    /// SwiGLU gating `a = silu(a) · b`.
    SiluMul,
    /// Residual add `a += b`.
    AddAssign,
    /// Bias add on every row, `a[r, j] += b[j]`.
    AddBias,
    /// Embedding gather from a `[d, V]` matrix in the given format.
    Embed(WeightFormat),
    /// Embedding gather from a `[V, d]` table.
    GatherRows,
    /// Cross-entropy of every row of logits.
    CrossEntropy,
    /// Fused decode: RMSNorm, Q/K/V projections, RoPE, K/V into the cache.
    NormQkvRope(WeightFormat),
    /// Fused decode: RMSNorm, gate and up projections, SwiGLU.
    NormSwiglu(WeightFormat),
}

/// Every kernel takes a 16-word uniform block (kernels using fewer words ignore the rest).
pub type KernelParams = [u32; 16];

/// Bytes of one uniform parameter block.
const PARAM_BYTES: u64 = 64;

fn params8(p: [u32; 8]) -> KernelParams {
    let mut out = [0; 16];
    out[..8].copy_from_slice(&p);
    out
}

/// Workgroups of a dispatch in each dimension.
type Groups = (usize, usize, usize);

impl GpuContext {
    fn pipeline(&self, kernel: Kernel) -> &wgpu::ComputePipeline {
        let k = &self.kernels;
        match kernel {
            Kernel::Matmul => &k.matmul,
            Kernel::MatmulWeights(f) => &self.weight_pipelines(f).matmul_weights,
            Kernel::Gemv(f) => &self.weight_pipelines(f).gemv,
            Kernel::GemvRows(f) => &self.weight_pipelines(f).gemv_rows,
            Kernel::NormQkvRope(f) => &self.weight_pipelines(f).norm_qkv_rope,
            Kernel::NormSwiglu(f) => &self.weight_pipelines(f).norm_swiglu,
            Kernel::RmsNorm => &k.rms_norm,
            Kernel::Rope => &k.rope,
            Kernel::Attention(f) => &self.kv_pipelines(f).attention,
            Kernel::AttentionTile(f) => &self.kv_pipelines(f).attention_tile,
            Kernel::AttentionDecode(f) => &self.kv_pipelines(f).attention_decode,
            Kernel::KvStore(f) => &self.kv_pipelines(f).kv_store,
            Kernel::SiluMul => &k.silu_mul,
            Kernel::AddAssign => &k.add_assign,
            Kernel::AddBias => &k.add_bias,
            Kernel::Embed(f) => &self.weight_pipelines(f).embed,
            Kernel::GatherRows => &self.train_pipelines().gather_rows,
            Kernel::CrossEntropy => &self.train_pipelines().cross_entropy,
        }
    }

    /// Bind group: binding 0 = 64-byte parameter block at `uniform_offset`, then `buffers`.
    fn bind_group(
        &self,
        kernel: Kernel,
        uniform: &wgpu::Buffer,
        uniform_offset: u64,
        buffers: &[&wgpu::Buffer],
    ) -> wgpu::BindGroup {
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: uniform,
                offset: uniform_offset,
                size: wgpu::BufferSize::new(PARAM_BYTES),
            }),
        }];
        for (i, b) in buffers.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: b.as_entire_binding() });
        }
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline(kernel).get_bind_group_layout(0),
            entries: &entries,
        })
    }
}

/// Destination for recorded kernels: an immediate command buffer ([`GpuBatch`]) or a
/// replayable plan ([`PlanBuilder`] / [`PlanUpdater`]).
pub trait KernelSink {
    /// The device kernels are recorded for.
    fn context(&self) -> &GpuContext;
    /// Records one dispatch of `kernel` over `groups` workgroups.
    fn emit(&mut self, kernel: Kernel, params: KernelParams, buffers: &[&GpuBuffer], groups: (u32, u32, u32));
}

/// Positions per page of the KV-cache: a tile of the attention kernels, or several, so that a
/// tile never spans two pages.
pub const KV_PAGE: usize = 256;

/// Where the tokens of a pass, and the sequences they belong to, are in a paged KV-cache.
#[derive(Clone, Copy)]
pub struct KvMap<'a> {
    /// A [`kv_token`] for each token of the pass.
    pub tokens: &'a GpuBuffer,
    /// The sequences' page tables: entry `i` of one is the page of the cache, [`KV_PAGE`] rows,
    /// that holds the sequence's positions from `i · KV_PAGE`.
    pub pages: &'a GpuBuffer,
}

/// An entry of [`KvMap::tokens`]: the token's position, the cache row for its key and value,
/// and the index in [`KvMap::pages`] of its sequence's page table.
pub fn kv_token(position: usize, row: usize, page_table: usize) -> [u32; 4] {
    [position as u32, row as u32, page_table as u32, 0]
}

/// Workgroups needed to cover `n` invocations of a 256-wide 1-D kernel.
fn groups_256(n: usize) -> usize {
    n.div_ceil(256)
}

/// Checks a dispatch against `max_compute_workgroups_per_dimension` (65535 on most devices).
/// Exceeding it is a wgpu validation error, so it must be rejected before recording.
fn checked_groups(ctx: &GpuContext, kernel: Kernel, groups: Groups) -> Result<(u32, u32, u32), GpuError> {
    let max = ctx.limits.max_compute_workgroups_per_dimension as usize;
    if groups.0 > max || groups.1 > max || groups.2 > max {
        return Err(GpuError::TooLarge(format!(
            "{kernel:?} dispatch {}x{}x{} exceeds {max} workgroups per dimension",
            groups.0, groups.1, groups.2
        )));
    }
    Ok((groups.0 as u32, groups.1 as u32, groups.2 as u32))
}

/// The transformer kernels, available on every [`KernelSink`].
/// Shapes and offsets for [`DecodeKernels::norm_qkv_rope`]. Offsets are element offsets: norm
/// weights and RoPE tables into the f32 weight buffer, projections into the projection
/// buffer (in the [`WeightFormat`]'s units), cache rows into the caches.
#[derive(Clone, Copy, Debug)]
pub struct NormQkvRope {
    pub d: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub d_head: usize,
    pub norm_off: usize,
    pub wq_off: usize,
    pub wk_off: usize,
    pub wv_off: usize,
    pub eps: f32,
    pub k_row_off: usize,
    pub v_row_off: usize,
    pub cos_off: usize,
    pub sin_off: usize,
    pub pos: usize,
    /// Offset of the concatenated Q, K and V biases (`[q_dim + 2 · kv_dim]`) in the f32
    /// weight buffer, if the model has them.
    pub bias_off: Option<usize>,
}

/// Shapes and offsets for [`DecodeKernels::norm_swiglu`] (offsets as in [`NormQkvRope`]).
#[derive(Clone, Copy, Debug)]
pub struct NormSwiglu {
    pub d: usize,
    pub ffn: usize,
    pub norm_off: usize,
    pub w_gate_off: usize,
    pub w_up_off: usize,
    pub eps: f32,
}

pub trait Kernels: KernelSink {
    /// `c[c_off..] (+)= op(a[a_off..]) · op(b[b_off..])`. Single-row, non-transposed products
    /// (decode) use a dedicated GEMV kernel, and products of a few rows another. The rest is
    /// computed in tiles, by a faster kernel if nothing is transposed or batched.
    fn matmul(
        &mut self,
        dims: &MatmulDims,
        a: (&GpuBuffer, usize),
        b: (&GpuBuffer, usize),
        c: (&GpuBuffer, usize),
    ) -> Result<(), GpuError> {
        self.matmul_weights(dims, a, b, c, WeightFormat::F32)
    }

    /// [`Kernels::matmul`] with `b` holding weights in `format` (see [`WeightFormat`]):
    /// its offset is in that format's units, and weights in any other than `F32` must be a plain
    /// row-major `[k, n]` matrix (no transpose, no batch). Arithmetic stays f32.
    fn matmul_weights(
        &mut self,
        dims: &MatmulDims,
        a: (&GpuBuffer, usize),
        b: (&GpuBuffer, usize),
        c: (&GpuBuffer, usize),
        format: WeightFormat,
    ) -> Result<(), GpuError> {
        let (few, left_over) = few_rows_max(format, dims.n);
        let rest = dims.m % TILE;
        if dims.m > TILE && (1..=left_over).contains(&rest) && dims.batch == 1 && !dims.a_trans && !dims.b_trans {
            let full = dims.m - rest;
            self.matmul_weights(&MatmulDims { m: full, ..*dims }, a, b, c, format)?;
            let (a, c) = ((a.0, a.1 + full * dims.k), (c.0, c.1 + full * dims.n));
            return self.matmul_weights(&MatmulDims { m: rest, ..*dims }, a, b, c, format);
        }
        let few_rows = dims.m > 1 && dims.m <= few && !dims.a_trans;
        if (dims.m == 1 || few_rows) && dims.batch == 1 && !dims.b_trans {
            let params = params8([
                dims.k as u32,
                dims.n as u32,
                a.1 as u32,
                b.1 as u32,
                c.1 as u32,
                dims.accumulate as u32,
                dims.m as u32,
                0,
            ]);
            let gemv = if few_rows { Kernel::GemvRows(format) } else { Kernel::Gemv(format) };
            let groups = (dims.n.div_ceil(GEMV_COLS), dims.m.div_ceil(GEMV_ROWS), 1);
            let groups = checked_groups(self.context(), gemv, groups)?;
            self.emit(gemv, params, &[a.0, b.0, c.0], groups);
            return Ok(());
        }
        let (kernel, params, groups) = dims.tiled((a.1, b.1, c.1), format)?;
        let groups = checked_groups(self.context(), kernel, groups)?;
        self.emit(kernel, params, &[a.0, b.0, c.0], groups);
        Ok(())
    }

    /// RMSNorm of `rows` rows of width `d`: `out[out_off..] = x[x_off..] · r ⊙ w[w_off..]`.
    fn rms_norm(
        &mut self,
        x: (&GpuBuffer, usize),
        w: (&GpuBuffer, usize),
        out: (&GpuBuffer, usize),
        rows: usize,
        d: usize,
        eps: f32,
    ) -> Result<(), GpuError> {
        let params = params8([rows as u32, d as u32, x.1 as u32, w.1 as u32, out.1 as u32, eps.to_bits(), 0, 0]);
        let groups = checked_groups(self.context(), Kernel::RmsNorm, (rows, 1, 1))?;
        self.emit(Kernel::RmsNorm, params, &[x.0, w.0, out.0], groups);
        Ok(())
    }

    /// In-place RoPE on `x`, laid out `[n, heads, d_head]`, with each token's position from
    /// `map`.
    #[allow(clippy::too_many_arguments)]
    fn rope(
        &mut self,
        x: &GpuBuffer,
        tables: &GpuBuffer,
        cos_off: usize,
        sin_off: usize,
        n: usize,
        heads: usize,
        d_head: usize,
        map: KvMap,
    ) -> Result<(), GpuError> {
        let pairs = n * heads * (d_head / 2);
        let (heads, half) = (heads as u32, (d_head / 2) as u32);
        let params = params8([pairs as u32, heads, half, 0, 0, cos_off as u32, sin_off as u32, 0]);
        let groups = checked_groups(self.context(), Kernel::Rope, (groups_256(pairs), 1, 1))?;
        self.emit(Kernel::Rope, params, &[x, tables, map.tokens], groups);
        Ok(())
    }

    /// Causal GQA for `n` new tokens, each against its sequence up to its own position, found
    /// through `map`: `q` and `out` are `[n, H_q, d_head]`, and the caches hold rows of
    /// `H_kv·d_head` values in `kv` format from word `off` on. The first `run` tokens are
    /// consecutive ones of one sequence, which can share what they read; the others can be of
    /// any sequence.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        q: &GpuBuffer,
        k_cache: &GpuBuffer,
        v_cache: &GpuBuffer,
        off: usize,
        out: &GpuBuffer,
        n: usize,
        run: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        d_head: usize,
        kv: KvFormat,
        map: KvMap,
    ) -> Result<(), GpuError> {
        assert!(run <= n, "a run of {run} in {n} tokens");
        if d_head > MAX_ATTENTION_HEAD_DIM {
            return Err(GpuError::TooLarge(format!("d_head {d_head} > {MAX_ATTENTION_HEAD_DIM}")));
        }
        let scale = 1.0 / (d_head as f32).sqrt();
        let params = params8([
            0,
            n_q_heads as u32,
            n_kv_heads as u32,
            d_head as u32,
            off as u32,
            off as u32,
            scale.to_bits(),
            kv.row_words(n_kv_heads * d_head) as u32,
        ]);
        let buffers = [q, k_cache, v_cache, out, map.tokens, map.pages];
        let narrow = narrow_heads(d_head);
        let tiled = if narrow && run >= ATTENTION_TILE_MIN_TOKENS { run } else { 0 };
        if tiled > 0 {
            let mut params = params;
            params[8] = tiled as u32;
            let kernel = Kernel::AttentionTile(kv);
            let groups = checked_groups(self.context(), kernel, (n_q_heads, tiled.div_ceil(ATTENTION_TILE), 1))?;
            self.emit(kernel, params, &buffers, groups);
        }
        if n > tiled {
            let mut params = params;
            params[0] = tiled as u32;
            let kernel = if narrow { Kernel::AttentionDecode(kv) } else { Kernel::Attention(kv) };
            let groups = checked_groups(self.context(), kernel, (n_q_heads, n - tiled, 1))?;
            self.emit(kernel, params, &buffers, groups);
        }
        Ok(())
    }

    /// Causal GQA within each of `batch` sequences of `seq` tokens, without a KV-cache: `q` and
    /// `out` are `[batch, seq, H_q, d_head]`, `k` and `v` `[batch, seq, H_kv, d_head]`. `map` gives
    /// every token its position in its sequence, and the page table `0, 1, …` to all of them.
    #[allow(clippy::too_many_arguments)]
    fn attention_sequences(
        &mut self,
        q: &GpuBuffer,
        k: &GpuBuffer,
        v: &GpuBuffer,
        out: &GpuBuffer,
        batch: usize,
        seq: usize,
        n_q_heads: usize,
        n_kv_heads: usize,
        d_head: usize,
        map: KvMap,
    ) -> Result<(), GpuError> {
        if d_head > MAX_ATTENTION_HEAD_DIM {
            return Err(GpuError::TooLarge(format!("d_head {d_head} > {MAX_ATTENTION_HEAD_DIM}")));
        }
        let kv_dim = n_kv_heads * d_head;
        let scale = 1.0 / (d_head as f32).sqrt();
        let params = |first: usize, off: usize| {
            let (hq, hkv, off) = (n_q_heads as u32, n_kv_heads as u32, off as u32);
            params8([first as u32, hq, hkv, d_head as u32, off, off, scale.to_bits(), kv_dim as u32])
        };
        let buffers = [q, k, v, out, map.tokens, map.pages];
        if narrow_heads(d_head) {
            let mut params = params(0, 0);
            params[8] = seq as u32;
            let kernel = Kernel::AttentionTile(KvFormat::F32);
            let groups = checked_groups(self.context(), kernel, (n_q_heads, seq.div_ceil(ATTENTION_TILE), batch))?;
            self.emit(kernel, params, &buffers, groups);
            return Ok(());
        }
        let kernel = Kernel::Attention(KvFormat::F32);
        let groups = checked_groups(self.context(), kernel, (n_q_heads, seq, 1))?;
        for b in 0..batch {
            self.emit(kernel, params(b * seq, b * seq * kv_dim), &buffers, groups);
        }
        Ok(())
    }

    /// Writes the embeddings of `ids[0..n]`, rows of the `[vocab, d]` `table`, to `out` (`[n, d]`).
    /// Ids are not range-checked on the device; callers must validate them first.
    fn gather_rows(
        &mut self,
        ids: &GpuBuffer,
        table: &GpuBuffer,
        out: &GpuBuffer,
        n: usize,
        d: usize,
    ) -> Result<(), GpuError> {
        let groups = checked_groups(self.context(), Kernel::GatherRows, (groups_256(n * d), 1, 1))?;
        let params = params8([(n * d) as u32, d as u32, 0, 0, 0, 0, 0, 0]);
        self.emit(Kernel::GatherRows, params, &[ids, table, out], groups);
        Ok(())
    }

    /// `losses[first + r] = -ln softmax(logits[r])[targets[first + r]]` for `rows` rows of `vocab`
    /// logits, and 0 where the target is not below `vocab`.
    fn cross_entropy(
        &mut self,
        logits: &GpuBuffer,
        targets: &GpuBuffer,
        losses: &GpuBuffer,
        first: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<(), GpuError> {
        let groups = checked_groups(self.context(), Kernel::CrossEntropy, (rows, 1, 1))?;
        let params = params8([vocab as u32, first as u32, 0, 0, 0, 0, 0, 0]);
        self.emit(Kernel::CrossEntropy, params, &[logits, targets, losses], groups);
        Ok(())
    }

    /// Converts `n` new rows of keys and values (`[n, kv_dim]` f32 each) into the cache rows
    /// that `map` gives them, in `kv` format. Row 0 of the caches is at word `off`, and rows
    /// are [`KvFormat::row_words`] apart.
    #[allow(clippy::too_many_arguments)]
    fn kv_store(
        &mut self,
        k: &GpuBuffer,
        v: &GpuBuffer,
        k_cache: &GpuBuffer,
        v_cache: &GpuBuffer,
        off: usize,
        n: usize,
        kv_dim: usize,
        kv: KvFormat,
        map: KvMap,
    ) -> Result<(), GpuError> {
        if !kv.supports(kv_dim) {
            return Err(GpuError::TooLarge(format!("{} KV-cache rows of {kv_dim} values", kv.name())));
        }
        let units = kv.units(kv_dim);
        let params = params8([n as u32, kv_dim as u32, off as u32, kv.row_words(kv_dim) as u32, units as u32, 0, 0, 0]);
        let kernel = Kernel::KvStore(kv);
        let groups = checked_groups(self.context(), kernel, ((n * units).div_ceil(64), 1, 1))?;
        self.emit(kernel, params, &[k, v, k_cache, v_cache, map.tokens], groups);
        Ok(())
    }

    /// `gate[i] = silu(gate[i]) · up[i]` for `len` elements.
    fn silu_mul(&mut self, gate: &GpuBuffer, up: &GpuBuffer, len: usize) -> Result<(), GpuError> {
        let groups = checked_groups(self.context(), Kernel::SiluMul, (groups_256(len), 1, 1))?;
        self.emit(Kernel::SiluMul, params8([len as u32, 0, 0, 0, 0, 0, 0, 0]), &[gate, up], groups);
        Ok(())
    }

    /// `a[a_off + r · width + j] += b[b_off + j]` for `rows` rows of `width`.
    fn add_bias(
        &mut self,
        a: (&GpuBuffer, usize),
        b: (&GpuBuffer, usize),
        rows: usize,
        width: usize,
    ) -> Result<(), GpuError> {
        let len = rows * width;
        let groups = checked_groups(self.context(), Kernel::AddBias, (groups_256(len), 1, 1))?;
        let params = params8([len as u32, a.1 as u32, b.1 as u32, width as u32, 0, 0, 0, 0]);
        self.emit(Kernel::AddBias, params, &[a.0, b.0], groups);
        Ok(())
    }

    /// `a[i] += b[i]` for `len` elements.
    fn add_assign(&mut self, a: &GpuBuffer, b: &GpuBuffer, len: usize) -> Result<(), GpuError> {
        let groups = checked_groups(self.context(), Kernel::AddAssign, (groups_256(len), 1, 1))?;
        self.emit(Kernel::AddAssign, params8([len as u32, 0, 0, 0, 0, 0, 0, 0]), &[a, b], groups);
        Ok(())
    }

    /// Writes the embeddings of `ids[0..n]` to `out` (`[n, d]`): columns `ids[t]` of the
    /// `[d, vocab]` matrix at `table.1` (encoded with [`WeightFormat::encode`], offset in its
    /// units), i.e. the transposed embedding table, as the output head stores it.
    /// Ids are not range-checked on the device; callers must validate them first.
    #[allow(clippy::too_many_arguments)]
    fn embed(
        &mut self,
        ids: &GpuBuffer,
        table: (&GpuBuffer, usize),
        out: &GpuBuffer,
        n: usize,
        d: usize,
        vocab: usize,
        format: WeightFormat,
    ) -> Result<(), GpuError> {
        let kernel = Kernel::Embed(format);
        let params = params8([(n * d) as u32, d as u32, table.1 as u32, vocab as u32, 0, 0, 0, 0]);
        let groups = checked_groups(self.context(), kernel, (groups_256(n * d), 1, 1))?;
        self.emit(kernel, params, &[ids, table.0, out], groups);
        Ok(())
    }
}

impl<T: KernelSink + ?Sized> Kernels for T {}

/// Width every matrix read by the fused decode kernels must be a multiple of: each thread
/// owns 8 adjacent output columns.
pub const FUSED_DECODE_COLUMNS: usize = 8;

/// Checks the shapes the fused decode kernels rely on: widths that are multiples of
/// [`FUSED_DECODE_COLUMNS`], an even head size (RoPE rotates pairs) and, for f16, even
/// matrix offsets (8 halves are read as 4 whole words).
fn check_fused(
    what: &str,
    format: WeightFormat,
    widths: &[usize],
    d_head: usize,
    offsets: &[usize],
) -> Result<(), GpuError> {
    if let Some(w) = widths.iter().find(|w| !w.is_multiple_of(FUSED_DECODE_COLUMNS)) {
        return Err(GpuError::TooLarge(format!("{what}: width {w} is not a multiple of {FUSED_DECODE_COLUMNS}")));
    }
    if !d_head.is_multiple_of(2) {
        return Err(GpuError::TooLarge(format!("{what}: odd head size {d_head}")));
    }
    if format == WeightFormat::F16 {
        if let Some(o) = offsets.iter().find(|o| !o.is_multiple_of(2)) {
            return Err(GpuError::TooLarge(format!("{what}: odd f16 matrix offset {o}")));
        }
    }
    Ok(())
}

/// Fused single-token kernels for the decode step (`decode.wgsl`).
pub trait DecodeKernels: KernelSink {
    /// For one token `x` (`[d]`): `x̂ = RMSNorm(x) ⊙ γ`, then `q = RoPE(x̂ Wq)` into `q`,
    /// `RoPE(x̂ Wk)` into the K cache row and `x̂ Wv` into the V cache row, in one dispatch.
    #[allow(clippy::too_many_arguments)]
    fn norm_qkv_rope(
        &mut self,
        x: &GpuBuffer,
        weights: &GpuBuffer,
        proj: &GpuBuffer,
        proj_format: WeightFormat,
        q: &GpuBuffer,
        k_cache: &GpuBuffer,
        v_cache: &GpuBuffer,
        s: &NormQkvRope,
    ) -> Result<(), GpuError> {
        check_fused("norm_qkv_rope", proj_format, &[s.q_dim, s.kv_dim], s.d_head, &[s.wq_off, s.wk_off, s.wv_off])?;
        let params: KernelParams = [
            s.d as u32,
            s.q_dim as u32,
            s.kv_dim as u32,
            s.d_head as u32,
            s.bias_off.unwrap_or(0) as u32,
            s.norm_off as u32,
            s.wq_off as u32,
            s.wk_off as u32,
            s.wv_off as u32,
            s.eps.to_bits(),
            s.k_row_off as u32,
            s.v_row_off as u32,
            s.cos_off as u32,
            s.sin_off as u32,
            s.pos as u32,
            s.bias_off.is_some() as u32,
        ];
        let kernel = Kernel::NormQkvRope(proj_format);
        let columns = s.q_dim + 2 * s.kv_dim;
        let groups = checked_groups(self.context(), kernel, (columns.div_ceil(FUSED_DECODE_GROUP_COLUMNS), 1, 1))?;
        self.emit(kernel, params, &[x, weights, proj, q, k_cache, v_cache], groups);
        Ok(())
    }

    /// For one token `x` (`[d]`): `out = silu(x̂ W_gate) ⊙ (x̂ W_up)` with `x̂ = RMSNorm(x) ⊙ γ`,
    /// in one dispatch.
    fn norm_swiglu(
        &mut self,
        x: &GpuBuffer,
        weights: &GpuBuffer,
        proj: &GpuBuffer,
        proj_format: WeightFormat,
        out: &GpuBuffer,
        s: &NormSwiglu,
    ) -> Result<(), GpuError> {
        check_fused("norm_swiglu", proj_format, &[s.ffn], 2, &[s.w_gate_off, s.w_up_off])?;
        let mut params: KernelParams = [0; 16];
        params[..6].copy_from_slice(&[
            s.d as u32,
            s.ffn as u32,
            s.norm_off as u32,
            s.w_gate_off as u32,
            s.w_up_off as u32,
            s.eps.to_bits(),
        ]);
        let kernel = Kernel::NormSwiglu(proj_format);
        let groups = checked_groups(self.context(), kernel, (s.ffn.div_ceil(FUSED_DECODE_GROUP_COLUMNS), 1, 1))?;
        self.emit(kernel, params, &[x, weights, proj, out], groups);
        Ok(())
    }
}

impl<T: KernelSink + ?Sized> DecodeKernels for T {}

/// Records kernels into one command buffer; [`GpuBatch::submit`] sends them to the queue.
/// Each dispatch creates its own parameter buffer and bind group (fine for one-off work).
pub struct GpuBatch<'a> {
    ctx: &'a GpuContext,
    encoder: wgpu::CommandEncoder,
}

impl KernelSink for GpuBatch<'_> {
    fn context(&self) -> &GpuContext {
        self.ctx
    }

    fn emit(&mut self, kernel: Kernel, params: KernelParams, buffers: &[&GpuBuffer], groups: (u32, u32, u32)) {
        if groups.0 == 0 || groups.1 == 0 || groups.2 == 0 {
            return;
        }
        let uniform = self.ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let raw: Vec<&wgpu::Buffer> = buffers.iter().map(|b| &b.buf).collect();
        let bind = self.ctx.bind_group(kernel, &uniform, 0, &raw);
        let mut pass =
            self.encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
        pass.set_pipeline(self.ctx.pipeline(kernel));
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, groups.2);
    }
}

impl GpuBatch<'_> {
    /// Copies `len` elements between buffers (must be different buffers).
    pub fn copy(&mut self, src: (&GpuBuffer, usize), dst: (&GpuBuffer, usize), len: usize) {
        self.encoder.copy_buffer_to_buffer(
            &src.0.buf,
            (src.1 * 4) as u64,
            &dst.0.buf,
            (dst.1 * 4) as u64,
            (len * 4) as u64,
        );
    }

    /// Submits the recorded work.
    pub fn submit(self) {
        self.ctx.queue.submit([self.encoder.finish()]);
    }
}

// ---------------------------------------------------------------------------------------------
// Replayable plans
// ---------------------------------------------------------------------------------------------

struct PlanStep {
    kernel: Kernel,
    bind: wgpu::BindGroup,
    groups: (u32, u32, u32),
}

/// A recorded sequence of dispatches whose bind groups are created once. Replaying it only
/// rewrites one uniform buffer holding every dispatch's parameters and encodes all dispatches
/// in a single compute pass — the per-token decode path.
pub struct GpuPlan {
    steps: Vec<PlanStep>,
    uniform: wgpu::Buffer,
    params: Vec<u32>,
    stride_words: usize,
}

/// One dispatch captured by a [`PlanBuilder`]: kernel, parameters, bound buffers, workgroups.
type RecordedDispatch = (Kernel, KernelParams, Vec<wgpu::Buffer>, (u32, u32, u32));

/// Collects dispatches for [`GpuPlan::build`].
pub struct PlanBuilder<'a> {
    ctx: &'a GpuContext,
    recorded: Vec<RecordedDispatch>,
}

impl KernelSink for PlanBuilder<'_> {
    fn context(&self) -> &GpuContext {
        self.ctx
    }

    fn emit(&mut self, kernel: Kernel, params: KernelParams, buffers: &[&GpuBuffer], groups: (u32, u32, u32)) {
        self.recorded.push((kernel, params, buffers.iter().map(|b| b.buf.clone()).collect(), groups));
    }
}

/// Rewrites a plan's parameters by replaying the same recording sequence.
pub struct PlanUpdater<'a> {
    ctx: &'a GpuContext,
    plan: &'a mut GpuPlan,
    cursor: usize,
}

impl KernelSink for PlanUpdater<'_> {
    fn context(&self) -> &GpuContext {
        self.ctx
    }

    fn emit(&mut self, kernel: Kernel, params: KernelParams, _buffers: &[&GpuBuffer], groups: (u32, u32, u32)) {
        let step = self.plan.steps.get(self.cursor);
        assert!(
            step.is_some_and(|s| s.kernel == kernel && s.groups == groups),
            "plan update diverged from the recorded plan at step {} of {}",
            self.cursor,
            self.plan.steps.len()
        );
        let base = self.cursor * self.plan.stride_words;
        self.plan.params[base..base + 16].copy_from_slice(&params);
        self.cursor += 1;
    }
}

impl GpuPlan {
    /// Records a plan by running `record` once against a [`PlanBuilder`].
    pub fn build(
        ctx: &GpuContext,
        record: impl FnOnce(&mut PlanBuilder<'_>) -> Result<(), GpuError>,
    ) -> Result<Self, GpuError> {
        let mut builder = PlanBuilder { ctx, recorded: Vec::new() };
        record(&mut builder)?;
        let align = ctx.limits.min_uniform_buffer_offset_alignment as u64;
        let stride = PARAM_BYTES.max(align).next_multiple_of(align);
        let stride_words = (stride / 4) as usize;
        let count = builder.recorded.len().max(1);
        let uniform = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("plan-params"),
            size: stride * count as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut params = vec![0u32; stride_words * count];
        let mut steps = Vec::with_capacity(builder.recorded.len());
        for (i, (kernel, p, buffers, groups)) in builder.recorded.into_iter().enumerate() {
            params[i * stride_words..i * stride_words + 16].copy_from_slice(&p);
            let raw: Vec<&wgpu::Buffer> = buffers.iter().collect();
            let bind = ctx.bind_group(kernel, &uniform, i as u64 * stride, &raw);
            steps.push(PlanStep { kernel, bind, groups });
        }
        Ok(Self { steps, uniform, params, stride_words })
    }

    /// Number of recorded dispatches.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// `true` if the plan records nothing.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Re-runs the recording sequence to refresh every dispatch's parameters. The sequence
    /// must issue the same kernels with the same workgroup counts as when the plan was built.
    pub fn update(
        &mut self,
        ctx: &GpuContext,
        record: impl FnOnce(&mut PlanUpdater<'_>) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        let mut updater = PlanUpdater { ctx, plan: self, cursor: 0 };
        record(&mut updater)?;
        let recorded = updater.cursor;
        assert_eq!(recorded, self.steps.len(), "plan update recorded {recorded} of {} dispatches", self.steps.len());
        Ok(())
    }

    /// Uploads the parameters and submits every dispatch in one compute pass.
    pub fn run(&self, ctx: &GpuContext) {
        ctx.queue.write_buffer(&self.uniform, 0, bytemuck::cast_slice(&self.params));
        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("plan") });
        {
            let mut pass = encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("plan"), timestamp_writes: None });
            for step in &self.steps {
                if step.groups.0 == 0 || step.groups.1 == 0 || step.groups.2 == 0 {
                    continue;
                }
                pass.set_pipeline(ctx.pipeline(step.kernel));
                pass.set_bind_group(0, &step.bind, &[]);
                pass.dispatch_workgroups(step.groups.0, step.groups.1, step.groups.2);
            }
        }
        ctx.queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    /// The shared test device, or `None` (tests then skip) on machines without a GPU.
    pub(crate) fn gpu() -> Option<&'static GpuContext> {
        static CTX: OnceLock<Option<GpuContext>> = OnceLock::new();
        CTX.get_or_init(|| match GpuContext::new() {
            Ok(c) => {
                eprintln!("testing on {}", c.description());
                Some(c)
            }
            Err(e) => {
                if std::env::var("FERRUM_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0") {
                    panic!("FERRUM_REQUIRE_GPU is set but no GPU is usable: {e}");
                }
                eprintln!("skipping GPU tests: {e}");
                None
            }
        })
        .as_ref()
    }

    /// A private context, for tests that deliberately break the device.
    fn own_gpu(what: &str) -> Option<GpuContext> {
        gpu()?; // honours FERRUM_REQUIRE_GPU and prints the skip message once
        match GpuContext::new() {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("skipping {what}: {e}");
                None
            }
        }
    }

    /// Every generated shader parses and validates, checked with naga on the CPU so that
    /// machines without a GPU (CI) catch shader errors too.
    #[test]
    fn every_shader_variant_compiles() {
        let mut sources = vec![
            (
                "transformer".to_string(),
                format!("{}{}", reduce_prelude(false), include_str!("shaders/transformer.wgsl")),
            ),
            (
                "transformer+subgroups".into(),
                format!("{}{}", reduce_prelude(true), include_str!("shaders/transformer.wgsl")),
            ),
        ];
        for subgroups in [false, true] {
            let source = format!("{}{}", reduce_prelude(subgroups), include_str!("shaders/train.wgsl"));
            sources.push((format!("train subgroups={subgroups}"), source));
        }
        for kv in KvFormat::ALL {
            for subgroups in [false, true] {
                sources.push((
                    format!("attention_{} subgroups={subgroups}", kv.name()),
                    kv::shader_source(kv, reduce_prelude(subgroups)),
                ));
            }
            sources.push((format!("attention_tile_{}", kv.name()), kv::tile_shader_source(kv)));
            sources.push((format!("attention_decode_{}", kv.name()), kv::decode_shader_source(kv)));
        }
        sources.push(("matmul".into(), include_str!("shaders/matmul.wgsl").into()));
        for format in WeightFormat::ALL {
            for subgroups in [false, true] {
                sources.extend(
                    weight_shader_sources(format, subgroups).map(|(l, s)| (format!("{l} subgroups={subgroups}"), s)),
                );
            }
        }
        // The dispatch sizes assume each shader's column threads × 8 columns.
        for (shader, cols) in [
            (include_str!("shaders/gemv.wgsl"), GEMV_COLS),
            (include_str!("shaders/gemv_rows.wgsl"), GEMV_COLS),
            (include_str!("shaders/decode.wgsl"), FUSED_DECODE_GROUP_COLUMNS),
        ] {
            assert!(shader.contains(&format!("const CT: u32 = {}u;", cols / 8)));
            assert!(shader.contains(&format!("const KS: u32 = {}u; // 256 / CT", 256 / (cols / 8))));
        }
        assert!(include_str!("shaders/gemv_rows.wgsl").contains(&format!("const RT: u32 = {GEMV_ROWS}u;")));
        for tiled in [include_str!("shaders/matmul.wgsl"), include_str!("shaders/matmul_weights.wgsl")] {
            assert!(tiled.contains(&format!("const BM: u32 = {TILE}u;\nconst BN: u32 = {TILE_COLS}u;")));
        }
        for (label, source) in sources {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{label}:\n{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{label}:\n{}", e.emit_to_string(&source)));
        }
    }

    #[test]
    fn linear_backward_matches_two_matmuls() {
        let Some(ctx) = gpu() else { return };
        for &(rows, k, n) in &[(1, 1, 1), (7, 13, 5), (300, 64, 130), (65, 129, 3)] {
            let (a, b, g) = (pseudo(rows * k, 1), pseudo(k * n, 2), pseudo(rows * n, 3));
            let mut want_ga = vec![0.0; rows * k];
            let mut want_gb = vec![0.0; k * n];
            ctx.matmul(&MatmulDims::single(rows, n, k, false, true, false), &g, &b, &mut want_ga).unwrap();
            ctx.matmul(&MatmulDims::single(k, rows, n, true, false, false), &a, &g, &mut want_gb).unwrap();
            let (mut ga, mut gb) = (vec![f32::NAN; rows * k], vec![f32::NAN; k * n]);
            ctx.linear_backward(rows, k, n, &a, &b, &g, Some(&mut ga), Some(&mut gb)).unwrap();
            assert_eq!((&ga, &gb), (&want_ga, &want_gb), "rows={rows} k={k} n={n}");
            // Either gradient alone.
            let mut only_a = vec![f32::NAN; rows * k];
            ctx.linear_backward(rows, k, n, &a, &b, &g, Some(&mut only_a), None).unwrap();
            assert_eq!(only_a, want_ga);
            let mut only_b = vec![f32::NAN; k * n];
            ctx.linear_backward(rows, k, n, &[], &b, &g, None, None).unwrap();
            ctx.linear_backward(rows, k, n, &a, &[], &g, None, Some(&mut only_b)).unwrap();
            assert_eq!(only_b, want_gb);
        }
    }

    #[test]
    fn weight_format_matmuls_match_f32_math_on_decoded_weights() {
        let Some(ctx) = gpu() else { return };
        // m = 1 takes the GEMV kernel, a few rows theirs, and more the tiled one. Ragged shapes
        // cover partial quantization groups, padded rows and both halves of a packed f16 word; a matrix
        // encoded after another exercises non-zero offsets.
        for format in WeightFormat::ALL {
            for &(m, k, n) in &[(1, 37, 51), (1, 384, 1024), (5, 33, 70), (4, 384, 1024), (70, 129, 65), (130, 46, 300)]
            {
                let a = pseudo(m * k, 1);
                let b = pseudo(k * n, 2);
                let mut words = Vec::new();
                format.encode(&pseudo(3 * 5, 3), 3, 5, &mut words);
                let b_off = format.encode(&b, k, n, &mut words);
                let b_seen = format.decode(&words, b_off, k, n);
                let mut want = vec![0.0f32; m * n];
                for i in 0..m {
                    for j in 0..n {
                        want[i * n + j] = (0..k).map(|q| a[i * k + q] * b_seen[q * n + j]).sum();
                    }
                }
                let (ab, bb, cb) = (
                    ctx.upload(&a, "a").unwrap(),
                    ctx.upload_u32(&words, "b").unwrap(),
                    ctx.zeros(m * n, "c").unwrap(),
                );
                let mut batch = ctx.batch();
                let dims = MatmulDims::single(m, k, n, false, false, false);
                batch.matmul_weights(&dims, (&ab, 0), (&bb, b_off), (&cb, 0), format).unwrap();
                batch.submit();
                let mut got = vec![0.0f32; m * n];
                ctx.read(&cb, 0, &mut got).unwrap();
                let err = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max);
                assert!(err < 1e-4 * (k as f32).sqrt(), "{format:?} m={m} k={k} n={n}: max error {err}");
            }
        }
        // upload_f16 matches the F16 encoding.
        let b = pseudo(9, 4);
        let mut words = Vec::new();
        WeightFormat::F16.encode(&b, 3, 3, &mut words);
        let mut got = vec![0.0f32; words.len()];
        ctx.read(&ctx.upload_f16(&b, "b16").unwrap(), 0, &mut got).unwrap();
        assert_eq!(got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), words);
    }

    /// Row counts on both sides of every switch between the kernels, alone and after full tiles,
    /// with offsets, storing and accumulating.
    #[test]
    fn every_number_of_rows_takes_a_kernel_that_covers_it() {
        let Some(ctx) = gpu() else { return };
        let (k, x_off, c_off) = (45, 3, 5);
        for (format, n) in WeightFormat::ALL.into_iter().flat_map(|f| [(f, 70), (f, 2050)]) {
            let (few, left_over) = few_rows_max(format, n);
            assert!(left_over <= few && few < TILE, "{format:?}: the rest must fit the few-row kernel");
            let w = pseudo(k * n, 2);
            let mut words = Vec::new();
            let w_off = format.encode(&w, k, n, &mut words);
            let w = format.decode(&words, w_off, k, n);
            let wb = ctx.upload_u32(&words, "w").unwrap();
            let after = [1, 2, left_over, left_over + 1].map(|r| TILE + r);
            let rows = [1, 2, few - 1, few, few + 1, TILE - 1, TILE];
            for m in rows.into_iter().chain(after).chain([2 * TILE, 2 * TILE + 3]) {
                let (x, c) = (pseudo(x_off + m * k, 1), pseudo(c_off + m * n + 7, 3));
                let xb = ctx.upload(&x, "x").unwrap();
                for accumulate in [false, true] {
                    let cb = ctx.upload(&c, "c").unwrap();
                    let dims = MatmulDims::single(m, k, n, false, false, accumulate);
                    let mut batch = ctx.batch();
                    batch.matmul_weights(&dims, (&xb, x_off), (&wb, w_off), (&cb, c_off), format).unwrap();
                    batch.submit();
                    let mut want = c.clone();
                    for (i, v) in want[c_off..c_off + m * n].iter_mut().enumerate() {
                        let row = &x[x_off + i / n * k..][..k];
                        let sum: f32 = row.iter().enumerate().map(|(q, x)| x * w[q * n + i % n]).sum();
                        *v = if accumulate { *v + sum } else { sum };
                    }
                    let what = format!("{format:?}, {m} rows, {n} columns, accumulate {accumulate}");
                    assert_close(&read_all(ctx, &cb), &want, 1e-3, &what);
                }
            }
        }
    }

    #[test]
    fn quantized_weights_reject_transposed_or_batched_products() {
        let Some(ctx) = gpu() else { return };
        let buf = ctx.zeros(64, "x").unwrap();
        let mut batch = ctx.batch();
        for dims in [
            MatmulDims::single(2, 8, 8, false, true, false),
            MatmulDims { batch: 2, ..MatmulDims::single(2, 8, 8, false, false, false) },
        ] {
            let err = batch.matmul_weights(&dims, (&buf, 0), (&buf, 0), (&buf, 0), WeightFormat::Q4).unwrap_err();
            assert!(matches!(err, GpuError::TooLarge(_)), "{err}");
        }
    }

    #[test]
    fn asynchronous_validation_error_is_returned_not_panicked() {
        let Some(ctx) = own_gpu("validation error test") else { return };
        let (a, b) = (ctx.upload(&[1.0; 8], "a").unwrap(), ctx.zeros(4, "b").unwrap());
        let mut out = [0.0f32; 4];
        ctx.read(&a, 0, &mut out).unwrap();
        // A copy past the end of `b` fails wgpu validation when the batch is submitted.
        let mut batch = ctx.batch();
        batch.copy((&a, 0), (&b, 0), 8);
        batch.submit();
        let err = ctx.read(&b, 0, &mut out).unwrap_err();
        assert!(matches!(err, GpuError::Device(_)), "{err}");
        // The context stays failed rather than returning results from a broken device.
        assert!(ctx.read(&a, 0, &mut out).is_err());
        assert!(ctx.zeros(4, "c").is_err());
        let dims = MatmulDims::single(2, 2, 2, false, false, false);
        assert!(ctx.matmul(&dims, &[1.0; 4], &[1.0; 4], &mut [0.0; 4]).is_err());
    }

    #[test]
    fn lost_device_is_returned_not_panicked() {
        let Some(ctx) = own_gpu("device loss test") else { return };
        let a = ctx.upload(&[1.0; 4], "a").unwrap();
        ctx.device.destroy();
        let mut out = [0.0f32; 4];
        let err = ctx.read(&a, 0, &mut out).unwrap_err();
        assert!(matches!(err, GpuError::Device(_)), "{err}");
    }

    pub(crate) fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    fn reference(d: &MatmulDims, a: &[f32], b: &[f32], c: &mut [f32]) {
        for bi in 0..d.batch {
            for i in 0..d.m {
                for j in 0..d.n {
                    let mut s = 0.0f64;
                    for p in 0..d.k {
                        let av =
                            if d.a_trans { a[bi * d.m * d.k + p * d.m + i] } else { a[bi * d.m * d.k + i * d.k + p] };
                        let bo = if d.b_shared { 0 } else { bi * d.k * d.n };
                        let bv = if d.b_trans { b[bo + j * d.k + p] } else { b[bo + p * d.n + j] };
                        s += av as f64 * bv as f64;
                    }
                    let idx = bi * d.m * d.n + i * d.n + j;
                    c[idx] = if d.accumulate { c[idx] + s as f32 } else { s as f32 };
                }
            }
        }
    }

    fn check(d: MatmulDims) {
        let Some(ctx) = gpu() else { return };
        let a = pseudo(d.a_len(), 1);
        let b = pseudo(d.b_len(), 2);
        let init = pseudo(d.c_len(), 3);
        let (mut got, mut want) = (init.clone(), init);
        ctx.matmul(&d, &a, &b, &mut got).unwrap();
        reference(&d, &a, &b, &mut want);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((g - w).abs() <= 1e-4 * (1.0 + w.abs()) * (d.k as f32).sqrt(), "{d:?} [{i}]: {g} vs {w}");
        }
    }

    #[test]
    fn matmul_matches_reference_on_ragged_shapes() {
        for (m, k, n) in [(1, 1, 1), (3, 5, 7), (64, 64, 64), (65, 17, 130), (1, 384, 300), (200, 33, 9)] {
            check(MatmulDims::single(m, k, n, false, false, false));
        }
    }

    #[test]
    fn matmul_handles_transposes_accumulate_and_batches() {
        for (at, bt) in [(true, false), (false, true), (true, true)] {
            // Several tiles each way, the last ones partial, and parts of blocks of 4.
            for (m, k, n) in [(37, 29, 41), (1, 5, 1), (64, 16, 128), (130, 47, 301), (9, 200, 130)] {
                check(MatmulDims::single(m, k, n, at, bt, false));
                check(MatmulDims::single(m, k, n, at, bt, true));
            }
        }
        check(MatmulDims::single(20, 30, 10, false, false, true));
        check(MatmulDims {
            batch: 6,
            m: 33,
            k: 16,
            n: 70,
            a_trans: false,
            b_trans: true,
            b_shared: false,
            accumulate: false,
        });
        check(MatmulDims {
            batch: 3,
            m: 10,
            k: 12,
            n: 14,
            a_trans: true,
            b_trans: false,
            b_shared: true,
            accumulate: true,
        });
    }

    #[test]
    fn matmul_zero_inner_dimension() {
        let Some(ctx) = gpu() else { return };
        let mut c = vec![5.0; 6];
        ctx.matmul(&MatmulDims::single(2, 0, 3, false, false, false), &[], &[], &mut c).unwrap();
        assert_eq!(c, vec![0.0; 6]);
    }

    #[test]
    fn oversized_dispatches_are_rejected_not_submitted() {
        let Some(ctx) = gpu() else { return };
        let max = ctx.limits.max_compute_workgroups_per_dimension as usize;
        // The check runs before anything touches the buffers, so tiny ones suffice.
        let (a, b) = (ctx.zeros(4, "a").unwrap(), ctx.zeros(4, "b").unwrap());
        let too_long = (max + 1) * 256;
        let mut batch = ctx.batch();
        assert!(matches!(batch.silu_mul(&a, &b, too_long), Err(GpuError::TooLarge(_))));
        assert!(matches!(batch.add_assign(&a, &b, too_long), Err(GpuError::TooLarge(_))));
        assert!(matches!(batch.embed(&a, (&b, 0), &a, max + 1, 256, 1, WeightFormat::F32), Err(GpuError::TooLarge(_))));
        assert!(matches!(batch.rms_norm((&a, 0), (&b, 0), (&a, 0), max + 1, 4, 1e-5), Err(GpuError::TooLarge(_))));
        assert!(matches!(
            batch.rope(&a, &b, 0, 0, max + 1, 1, 512, KvMap { tokens: &a, pages: &a }),
            Err(GpuError::TooLarge(_))
        ));
        let gemv = MatmulDims::single(1, 1, (max + 1) * GEMV_COLS, false, false, false);
        assert!(matches!(batch.matmul(&gemv, (&a, 0), (&b, 0), (&a, 0)), Err(GpuError::TooLarge(_))));
        // The same kernels within the limit are accepted.
        batch.silu_mul(&a, &b, 4).unwrap();
        batch.submit();
    }

    fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= tol * (1.0 + w.abs()), "{what}[{i}]: {g} vs {w}");
        }
    }

    fn read_all(ctx: &GpuContext, b: &GpuBuffer) -> Vec<f32> {
        let mut out = vec![0.0; b.len()];
        ctx.read(b, 0, &mut out).unwrap();
        out
    }

    #[test]
    fn resident_gemv_and_matmul_with_offsets() {
        let Some(ctx) = gpu() else { return };
        let (k, n) = (70, 130);
        let x = pseudo(5 + k, 10);
        let w = pseudo(3 + k * n, 11);
        let (xb, wb) = (ctx.upload(&x, "x").unwrap(), ctx.upload(&w, "w").unwrap());
        let cb = ctx.zeros(2 + n, "c").unwrap();
        let mut batch = ctx.batch();
        batch.matmul(&MatmulDims::single(1, k, n, false, false, false), (&xb, 5), (&wb, 3), (&cb, 2)).unwrap();
        batch.submit();
        let got = read_all(ctx, &cb);
        let want: Vec<f32> = (0..n).map(|j| (0..k).map(|q| x[5 + q] * w[3 + q * n + j]).sum()).collect();
        assert_close(&got[2..], &want, 1e-4, "gemv");
        assert_eq!(&got[..2], &[0.0, 0.0]);

        // Multi-row product through the tiled kernel with offsets.
        let m = 3;
        let xs = pseudo(m * k, 12);
        let xsb = ctx.upload(&xs, "xs").unwrap();
        let out = ctx.zeros(m * n, "out").unwrap();
        let mut batch = ctx.batch();
        batch.matmul(&MatmulDims::single(m, k, n, false, false, false), (&xsb, 0), (&wb, 3), (&out, 0)).unwrap();
        batch.submit();
        let got = read_all(ctx, &out);
        for r in 0..m {
            let want: Vec<f32> = (0..n).map(|j| (0..k).map(|q| xs[r * k + q] * w[3 + q * n + j]).sum()).collect();
            assert_close(&got[r * n..(r + 1) * n], &want, 1e-4, "tiled");
        }
    }

    #[test]
    fn rms_norm_rope_silu_add_embed_kernels() {
        let Some(ctx) = gpu() else { return };
        let (rows, d) = (3, 300);
        let x = pseudo(rows * d, 20);
        let w = pseudo(7 + d, 21);
        let (xb, wb, ob) =
            (ctx.upload(&x, "x").unwrap(), ctx.upload(&w, "w").unwrap(), ctx.zeros(rows * d, "o").unwrap());
        let mut batch = ctx.batch();
        batch.rms_norm((&xb, 0), (&wb, 7), (&ob, 0), rows, d, 1e-5).unwrap();
        batch.submit();
        let mut want = vec![0.0; rows * d];
        for r in 0..rows {
            let row = &x[r * d..(r + 1) * d];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-5).sqrt();
            for i in 0..d {
                want[r * d + i] = row[i] * inv * w[7 + i];
            }
        }
        assert_close(&read_all(ctx, &ob), &want, 1e-4, "rms_norm");

        // RoPE: [n=2, heads=3, d_head=4] starting at position 5; tables [16, 2].
        let (n, heads, dh, start) = (2, 3, 4, 5);
        let half = dh / 2;
        let cos: Vec<f32> = (0..16 * half).map(|i| (i as f32 * 0.1).cos()).collect();
        let sin: Vec<f32> = (0..16 * half).map(|i| (i as f32 * 0.1).sin()).collect();
        let tables: Vec<f32> = cos.iter().chain(&sin).copied().collect();
        let tb = ctx.upload(&tables, "tables").unwrap();
        let q = pseudo(n * heads * dh, 22);
        let qb = ctx.upload(&q, "q").unwrap();
        let mut batch = ctx.batch();
        let tokens: Vec<u32> = (0..n).flat_map(|t| kv_token(start + t, 0, 0)).collect();
        let tokens = ctx.upload_u32(&tokens, "tokens").unwrap();
        batch.rope(&qb, &tb, 0, 16 * half, n, heads, dh, KvMap { tokens: &tokens, pages: &tokens }).unwrap();
        batch.submit();
        let mut want = q.clone();
        for t in 0..n {
            for h in 0..heads {
                for i in 0..half {
                    let base = (t * heads + h) * dh + 2 * i;
                    let (c, s) = (cos[(start + t) * half + i], sin[(start + t) * half + i]);
                    let (a, b) = (q[base], q[base + 1]);
                    want[base] = a * c - b * s;
                    want[base + 1] = a * s + b * c;
                }
            }
        }
        assert_close(&read_all(ctx, &qb), &want, 1e-5, "rope");

        let g = pseudo(1000, 23);
        let u = pseudo(1000, 24);
        let (gb, ub) = (ctx.upload(&g, "g").unwrap(), ctx.upload(&u, "u").unwrap());
        let mut batch = ctx.batch();
        batch.silu_mul(&gb, &ub, 1000).unwrap();
        batch.add_assign(&ub, &gb, 1000).unwrap(); // u += silu(g)·u
        batch.submit();
        let sm: Vec<f32> = g.iter().zip(&u).map(|(a, b)| a / (1.0 + (-a).exp()) * b).collect();
        assert_close(&read_all(ctx, &gb), &sm, 1e-5, "silu_mul");
        let added: Vec<f32> = u.iter().zip(&sm).map(|(a, b)| a + b).collect();
        assert_close(&read_all(ctx, &ub), &added, 1e-5, "add_assign");

        // Bias on 3 rows of width 7, starting at element 5 of `a` and 2 of `b`.
        let (av, bv) = (pseudo(5 + 21, 26), pseudo(2 + 7, 27));
        let (ab, bb) = (ctx.upload(&av, "a").unwrap(), ctx.upload(&bv, "b").unwrap());
        let mut batch = ctx.batch();
        batch.add_bias((&ab, 5), (&bb, 2), 3, 7).unwrap();
        batch.submit();
        let mut want = av.clone();
        for i in 0..21 {
            want[5 + i] += bv[2 + i % 7];
        }
        assert_close(&read_all(ctx, &ab), &want, 1e-6, "add_bias");

        // Embeddings: columns of a [d, V] matrix, in every format, at a non-zero offset.
        let (d, vocab, ids) = (40, 13, [7u32, 0, 12, 7]);
        let table = pseudo(d * vocab, 25);
        let idb = ctx.zeros(ids.len(), "ids").unwrap();
        ctx.write_u32(&idb, 0, &ids);
        let eb = ctx.zeros(ids.len() * d, "e").unwrap();
        for format in WeightFormat::ALL {
            let mut words = vec![0u32; 3];
            let off = format.encode(&table, d, vocab, &mut words);
            let seen = format.decode(&words, off, d, vocab);
            let tbl = ctx.upload_u32(&words, "table").unwrap();
            let mut batch = ctx.batch();
            batch.embed(&idb, (&tbl, off), &eb, ids.len(), d, vocab, format).unwrap();
            batch.submit();
            let want: Vec<f32> =
                ids.iter().flat_map(|&id| (0..d).map(move |i| i * vocab + id as usize)).map(|j| seen[j]).collect();
            assert_eq!(read_all(ctx, &eb), want, "embed {format:?}");
        }
    }

    /// f64 causal GQA over decoded caches `[T, kvd]`, for `n` queries at `start..`.
    #[allow(clippy::too_many_arguments)]
    fn reference_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        start: usize,
        n: usize,
        hq: usize,
        hkv: usize,
        dh: usize,
    ) -> Vec<f32> {
        let kvd = hkv * dh;
        let mut want = vec![0.0; n * hq * dh];
        for t in 0..n {
            for h in 0..hq {
                let kh = h / (hq / hkv);
                let len = start + t + 1;
                let qv = &q[(t * hq + h) * dh..][..dh];
                let sc: Vec<f64> = (0..len)
                    .map(|s| {
                        let dot: f64 = qv.iter().zip(&k[s * kvd + kh * dh..][..dh]).map(|(a, b)| (a * b) as f64).sum();
                        dot / (dh as f64).sqrt()
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|x| (x - mx).exp()).collect();
                let sum: f64 = e.iter().sum();
                for d in 0..dh {
                    let o: f64 = (0..len).map(|s| e[s] / sum * v[s * kvd + kh * dh + d] as f64).sum();
                    want[(t * hq + h) * dh + d] = o as f32;
                }
            }
        }
        want
    }

    /// Where sequences of the given lengths are in a cache whose pages are handed out from the
    /// last to the first, taking turns, so that no sequence is contiguous or in order.
    struct Scattered {
        /// Page tables of `stride` entries each.
        tables: Vec<u32>,
        stride: usize,
        rows: usize,
    }

    impl Scattered {
        fn new(lengths: &[usize]) -> Self {
            let pages: Vec<usize> = lengths.iter().map(|l| l.div_ceil(KV_PAGE)).collect();
            let stride = pages.iter().copied().max().unwrap();
            let total: usize = pages.iter().sum();
            let mut tables = vec![u32::MAX; lengths.len() * stride];
            let mut next = total as u32;
            for i in 0..stride {
                for (s, _) in pages.iter().enumerate().filter(|(_, &n)| i < n) {
                    next -= 1;
                    tables[s * stride + i] = next;
                }
            }
            Self { tables, stride, rows: total * KV_PAGE }
        }

        fn row(&self, seq: usize, pos: usize) -> usize {
            self.tables[seq * self.stride + pos / KV_PAGE] as usize * KV_PAGE + pos % KV_PAGE
        }

        /// [`KvMap::tokens`] for `(sequence, position)` pairs.
        fn tokens(&self, ctx: &GpuContext, at: impl IntoIterator<Item = (usize, usize)>) -> GpuBuffer {
            let words: Vec<u32> =
                at.into_iter().flat_map(|(s, pos)| kv_token(pos, self.row(s, pos), s * self.stride)).collect();
            ctx.upload_u32(&words, "tokens").unwrap()
        }
    }

    /// The first `len` rows of a sequence, decoded.
    #[allow(clippy::too_many_arguments)]
    fn decode_rows(
        ctx: &GpuContext,
        cache: &GpuBuffer,
        off: usize,
        at: &Scattered,
        seq: usize,
        len: usize,
        kvd: usize,
        kv: KvFormat,
    ) -> Vec<f32> {
        let rw = kv.row_words(kvd);
        let words: Vec<u32> = read_all(ctx, cache).iter().map(|x| x.to_bits()).collect();
        (0..len).flat_map(|pos| kv.decode_row(&words[off + at.row(seq, pos) * rw..][..rw], kvd)).collect()
    }

    #[test]
    fn attention_kernel_matches_reference() {
        let Some(ctx) = gpu() else { return };
        // (hq, hkv, dh, start_pos, n, scale of q): within one 256-key tile, across tiles,
        // past the old 2048-token limit, and scores large enough that the running max moves
        // by more than exp's range (the rescaling must keep it exact). Each in every KV
        // format: rows written by kv_store, the reference built from the rows decoded on the
        // host, so it checks the kernels' reading as well as their arithmetic.
        let cases = [
            (4, 2, 32, 3, 2, 1.0),
            (4, 1, 32, 250, 9, 1.0),
            (6, 2, 64, 700, 3, 4.0),
            (2, 2, 128, 4999, 2, 1.0),
            (8, 4, 64, 2600, 1, 30.0),
            (3, 3, 96, 40, 5, 1.0),
            // The tiled kernel: several blocks of queries, the last one partial, from an empty
            // cache and from a used one; head sizes that fill a slice of 16 only partly.
            (4, 2, 64, 0, 200, 1.0),
            (4, 2, 64, 1000, 130, 30.0),
            (8, 8, 20, 61, 70, 4.0),
            (2, 2, 16, 0, 64, 1.0),
            (3, 1, 64, 127, 65, 1.0),
            // Head sizes it does not take.
            (2, 2, 96, 5, 70, 1.0),
            (16, 16, 18, 600, 1, 1.0),
            // The decode kernel: one key, splits without keys, a partial last tile, and a
            // head that fills only 5 of its 16 groups.
            (4, 2, 64, 0, 1, 1.0),
            (4, 2, 64, 20, 1, 1.0),
            (4, 1, 64, 4100, 2, 30.0),
            (8, 8, 20, 511, 1, 4.0),
        ];
        for (seed, (hq, hkv, dh, start, n, q_scale)) in cases.into_iter().enumerate() {
            let t_max = start + n;
            let kvd = hkv * dh;
            let at = Scattered::new(&[t_max]);
            let pages = ctx.upload_u32(&at.tables, "pages").unwrap();
            let all = at.tokens(ctx, (0..t_max).map(|pos| (0, pos)));
            let new = at.tokens(ctx, (start..t_max).map(|pos| (0, pos)));
            let s = seed as u32 * 10;
            let q: Vec<f32> = pseudo(n * hq * dh, 30 + s).iter().map(|x| x * q_scale).collect();
            let (k, v) = (pseudo(t_max * kvd, 31 + s), pseudo(t_max * kvd, 32 + s));
            let (qb, kb, vb) =
                (ctx.upload(&q, "q").unwrap(), ctx.upload(&k, "k").unwrap(), ctx.upload(&v, "v").unwrap());
            for kv in KvFormat::ALL {
                let rw = kv.row_words(kvd);
                // A few words before the first row, so offsets are exercised.
                let off = 3;
                let (kc, vc) =
                    (ctx.zeros(off + at.rows * rw, "kc").unwrap(), ctx.zeros(off + at.rows * rw, "vc").unwrap());
                let ob = ctx.zeros(n * hq * dh, "o").unwrap();
                let mut batch = ctx.batch();
                let map = |tokens| KvMap { tokens, pages: &pages };
                batch.kv_store(&kb, &vb, &kc, &vc, off, t_max, kvd, kv, map(&all)).unwrap();
                batch.attention(&qb, &kc, &vc, off, &ob, n, n, hq, hkv, dh, kv, map(&new)).unwrap();
                batch.submit();
                let (kd, vd) = (
                    decode_rows(ctx, &kc, off, &at, 0, t_max, kvd, kv),
                    decode_rows(ctx, &vc, off, &at, 0, t_max, kvd, kv),
                );
                let want = reference_attention(&q, &kd, &vd, start, n, hq, hkv, dh);
                assert_close(&read_all(ctx, &ob), &want, 1e-4, &format!("attention case {seed} {kv:?}"));
            }
        }
        let (qb, ob) = (ctx.zeros(512, "q").unwrap(), ctx.zeros(512, "o").unwrap());
        let mut batch = ctx.batch();
        let dh = MAX_ATTENTION_HEAD_DIM + 2;
        let map = KvMap { tokens: &qb, pages: &qb };
        assert!(batch.attention(&qb, &qb, &qb, 0, &ob, 1, 1, 1, 1, dh, KvFormat::F32, map).is_err());
    }

    /// A token of each of several sequences in one pass: rotated by its own position, stored in
    /// its own row with no other row touched, and attending to its own sequence.
    #[test]
    fn tokens_of_different_sequences_share_a_pass() {
        let Some(ctx) = gpu() else { return };
        let (hq, hkv, off) = (4, 2, 5);
        // (sequence, position) of each token: unequal lengths, one sequence empty before, and
        // five of them, which must not be taken for consecutive tokens.
        let tokens = [(2, 599), (0, 0), (1, 256), (4, 70), (3, 255)];
        let lengths: Vec<usize> = (0..5).map(|s| tokens.iter().find(|t| t.0 == s).unwrap().1 + 1).collect();
        let at = Scattered::new(&lengths);
        let pages = ctx.upload_u32(&at.tables, "pages").unwrap();
        let history_at: Vec<_> = (0..5).flat_map(|s| (0..lengths[s]).map(move |pos| (s, pos))).collect();
        let n = tokens.len();
        // Both the kernel for narrow heads and the one for the others.
        for dh in [32, 96] {
            let kvd = hkv * dh;
            let (all, new) = (at.tokens(ctx, history_at.iter().copied()), at.tokens(ctx, tokens));
            let map = |tokens| KvMap { tokens, pages: &pages };
            let half = dh / 2;
            let angles: Vec<f32> = pseudo(600 * half, 50).iter().map(|x| x * 3.0).collect();
            let rope: Vec<f32> = angles.iter().map(|a| a.cos()).chain(angles.iter().map(|a| a.sin())).collect();
            let rope_b = ctx.upload(&rope, "rope").unwrap();
            let rotate = |x: &[f32], heads: usize| -> Vec<f32> {
                let mut y = x.to_vec();
                for (i, pair) in y.chunks_mut(2).enumerate() {
                    let a = angles[tokens[i / half / heads].1 * half + i % half];
                    let (p, q) = (pair[0], pair[1]);
                    (pair[0], pair[1]) = (p * a.cos() - q * a.sin(), p * a.sin() + q * a.cos());
                }
                y
            };
            let rows = history_at.len();
            let (q, k, v) = (pseudo(n * hq * dh, 53), pseudo(n * kvd, 54), pseudo(n * kvd, 55));
            let up = |x: &[f32]| ctx.upload(x, "x").unwrap();
            let (hk, hv) = (up(&pseudo(rows * kvd, 51)), up(&pseudo(rows * kvd, 52)));
            for kv in KvFormat::ALL {
                let cache = || ctx.zeros(off + at.rows * kv.row_words(kvd), "cache").unwrap();
                let (kc, vc, qb, kb, vb) = (cache(), cache(), up(&q), up(&k), up(&v));
                let out = ctx.zeros(n * hq * dh, "out").unwrap();
                let read = |s: usize| {
                    let rows = |c| decode_rows(ctx, c, off, &at, s, lengths[s], kvd, kv);
                    (rows(&kc), rows(&vc))
                };
                let mut b = ctx.batch();
                b.kv_store(&hk, &hv, &kc, &vc, off, rows, kvd, kv, map(&all)).unwrap();
                b.submit();
                let before: Vec<_> = (0..5).map(read).collect();
                let mut b = ctx.batch();
                b.rope(&qb, &rope_b, 0, 600 * half, n, hq, dh, map(&new)).unwrap();
                b.rope(&kb, &rope_b, 0, 600 * half, n, hkv, dh, map(&new)).unwrap();
                b.kv_store(&kb, &vb, &kc, &vc, off, n, kvd, kv, map(&new)).unwrap();
                b.attention(&qb, &kc, &vc, off, &out, n, 0, hq, hkv, dh, kv, map(&new)).unwrap();
                b.submit();
                let (got, q, k) = (read_all(ctx, &out), rotate(&q, hq), rotate(&k, hkv));
                for (t, &(s, pos)) in tokens.iter().enumerate() {
                    let what = format!("sequence {s}, d_head {dh}, {kv:?}");
                    let (kd, vd) = read(s);
                    assert_eq!(
                        (&kd[..pos * kvd], &vd[..pos * kvd]),
                        (&before[s].0[..pos * kvd], &before[s].1[..pos * kvd])
                    );
                    // q8 rounds to 1/254 of the largest value of a block, which is below 1.5.
                    let tolerance = if kv == KvFormat::Q8 { 7e-3 } else { 2e-3 };
                    assert_close(&kd[pos * kvd..], &k[t * kvd..][..kvd], tolerance, &what);
                    assert_close(&vd[pos * kvd..], &v[t * kvd..][..kvd], tolerance, &what);
                    let want = reference_attention(&q[t * hq * dh..][..hq * dh], &kd, &vd, pos, 1, hq, hkv, dh);
                    assert_close(&got[t * hq * dh..][..hq * dh], &want, 1e-4, &what);
                }
            }
        }
    }

    /// Stored rows decode to the input within the format's rounding: exact for f32, an f16
    /// rounding for f16, half a quantization step (max|block| / 254) for q8.
    #[test]
    fn kv_store_rounds_within_each_format() {
        let Some(ctx) = gpu() else { return };
        let (n, kvd) = (5, 96);
        let mut k = pseudo(n * kvd, 3);
        k[40] = 9.0; // an outlier coarsens only its own block
        let v: Vec<f32> = pseudo(n * kvd, 4).iter().map(|x| x * 1e-3).collect();
        let (kb, vb) = (ctx.upload(&k, "k").unwrap(), ctx.upload(&v, "v").unwrap());
        let at = Scattered { tables: vec![0], stride: 1, rows: n };
        let tokens = at.tokens(ctx, (0..n).map(|pos| (0, pos)));
        let map = KvMap { tokens: &tokens, pages: &tokens };
        for kv in KvFormat::ALL {
            let rw = kv.row_words(kvd);
            let (kc, vc) = (ctx.zeros(n * rw, "kc").unwrap(), ctx.zeros(n * rw, "vc").unwrap());
            let mut batch = ctx.batch();
            batch.kv_store(&kb, &vb, &kc, &vc, 0, n, kvd, kv, map).unwrap();
            batch.submit();
            for (src, buf) in [(&k, &kc), (&v, &vc)] {
                let words: Vec<u32> = read_all(ctx, buf).iter().map(|x| x.to_bits()).collect();
                let got: Vec<f32> = words.chunks(rw).flat_map(|r| kv.decode_row(r, kvd)).collect();
                for (b, (xs, gs)) in src.chunks(32).zip(got.chunks(32)).enumerate() {
                    let amax = xs.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    for (x, g) in xs.iter().zip(gs) {
                        let tol = match kv {
                            KvFormat::F32 => 0.0,
                            // Relative, down to f16's subnormal spacing (2^-24).
                            KvFormat::F16 => x.abs() * 1e-3 + 6e-8,
                            KvFormat::Q8 => amax / 254.0 * 1.01 + amax * 1e-3,
                        };
                        assert!((x - g).abs() <= tol, "{kv:?} block {b}: {x} vs {g}");
                    }
                }
            }
        }
        let mut batch = ctx.batch();
        assert!(batch.kv_store(&kb, &vb, &kb, &vb, 0, 1, 33, KvFormat::Q8, map).is_err());
    }

    #[test]
    fn copies_within_a_buffer() {
        let Some(ctx) = gpu() else { return };
        let x: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let buf = ctx.upload(&x, "x").unwrap();
        let scratch = ctx.zeros(4, "scratch").unwrap();
        // The second move overlaps itself, and the third reads what the first wrote.
        ctx.copy_within(&buf, &scratch, 3, [(0, 10), (4, 5), (10, 17)]);
        let mut want = x;
        want.copy_within(0..3, 10);
        want.copy_within(4..7, 5);
        want.copy_within(10..13, 17);
        assert_eq!(read_all(ctx, &buf), want);
    }

    #[test]
    fn plan_replays_with_updated_parameters() {
        let Some(ctx) = gpu() else { return };
        let (k, n) = (16, 8);
        let x = pseudo(2 * k, 40);
        let w = pseudo(k * n, 41);
        let (xb, wb, out) =
            (ctx.upload(&x, "x").unwrap(), ctx.upload(&w, "w").unwrap(), ctx.zeros(2 * n, "out").unwrap());
        let record = |row: usize, sink: &mut dyn KernelSink| {
            // Row `row` of x times W, written to output row `row`.
            sink.matmul(&MatmulDims::single(1, k, n, false, false, false), (&xb, row * k), (&wb, 0), (&out, row * n))
        };
        let mut plan = GpuPlan::build(ctx, |b| record(0, b)).unwrap();
        assert_eq!(plan.len(), 1);
        plan.run(ctx);
        plan.update(ctx, |u| record(1, u)).unwrap();
        plan.run(ctx);
        let got = read_all(ctx, &out);
        for row in 0..2 {
            let want: Vec<f32> = (0..n).map(|j| (0..k).map(|q| x[row * k + q] * w[q * n + j]).sum()).collect();
            assert_close(&got[row * n..(row + 1) * n], &want, 1e-5, "plan");
        }
    }

    #[test]
    fn software_adapters_are_rejected() {
        use wgpu::{Backend, DeviceType};
        let score = |t, b| adapter_score_with(t, b, false);
        assert_eq!(score(DeviceType::Cpu, Backend::Vulkan), None);
        let discrete = score(DeviceType::DiscreteGpu, Backend::Vulkan).unwrap();
        let integrated = score(DeviceType::IntegratedGpu, Backend::Vulkan).unwrap();
        assert!(discrete > integrated);
        assert!(integrated > score(DeviceType::IntegratedGpu, Backend::Gl).unwrap());
        // The opt-in accepts a software adapter, but any hardware adapter still wins.
        let software = adapter_score_with(DeviceType::Cpu, Backend::Vulkan, true).unwrap();
        assert!(software < adapter_score_with(DeviceType::VirtualGpu, Backend::Gl, true).unwrap());
    }
}
