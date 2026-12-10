//! # ferrum-gpu
//!
//! Portable GPU compute for FerrumLM on top of `wgpu` (Vulkan, Metal or DX12).
//!
//! * [`GpuContext::new`] picks the best **hardware** adapter (discrete before integrated).
//!   Software rasterisers such as llvmpipe are rejected, because FerrumLM's native CPU
//!   kernels beat them. A missing GPU is reported as an error so callers can fall back
//!   to the CPU.
//! * [`GpuContext::matmul`] runs a batched, strided SGEMM on host slices (training path).
//!
//! See `docs/07-gpu-backend.md`.

use std::fmt;
use std::sync::Mutex;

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
}

/// Matmul output tile edge (must match `BM`/`BN` in `matmul.wgsl`).
const TILE: usize = 64;

/// Grow-only staging buffers reused across host-side matmuls.
#[derive(Default)]
struct HostPool {
    a: Option<wgpu::Buffer>,
    b: Option<wgpu::Buffer>,
    c: Option<wgpu::Buffer>,
    staging: Option<wgpu::Buffer>,
}

/// An open GPU device with compiled FerrumLM kernels.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    limits: wgpu::Limits,
    matmul: wgpu::ComputePipeline,
    pool: Mutex<HostPool>,
}

impl fmt::Debug for GpuContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuContext").field("adapter", &self.info.name).field("backend", &self.info.backend).finish()
    }
}

/// Preference order for adapter types; `None` means "never use".
fn adapter_score(device_type: wgpu::DeviceType, backend: wgpu::Backend) -> Option<u32> {
    let kind = match device_type {
        wgpu::DeviceType::DiscreteGpu => 30,
        wgpu::DeviceType::IntegratedGpu => 20,
        wgpu::DeviceType::VirtualGpu | wgpu::DeviceType::Other => 10,
        wgpu::DeviceType::Cpu => return None,
    };
    let backend = match backend {
        wgpu::Backend::Vulkan | wgpu::Backend::Metal | wgpu::Backend::Dx12 => 2,
        _ => 0,
    };
    Some(kind + backend)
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ferrum"),
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| GpuError::Unavailable(format!("{}: {e}", info.name)))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("matmul"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/matmul.wgsl").into()),
        });
        let matmul = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("matmul"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Ok(Self { device, queue, info, limits, matmul, pool: Mutex::new(HostPool::default()) })
    }

    /// Adapter name, e.g. "NVIDIA GeForce RTX 2050".
    pub fn adapter_name(&self) -> &str {
        &self.info.name
    }

    /// Human-readable adapter description: name, type and API.
    pub fn description(&self) -> String {
        format!("{} ({:?}, {:?})", self.info.name, self.info.device_type, self.info.backend)
    }

    /// Largest storage buffer the device can bind, in bytes.
    pub fn max_buffer_bytes(&self) -> u64 {
        (self.limits.max_storage_buffer_binding_size as u64).min(self.limits.max_buffer_size)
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
        let gx = dims.n.div_ceil(TILE);
        let gy = dims.m.div_ceil(TILE);
        let max = self.limits.max_compute_workgroups_per_dimension as usize;
        if gx > max || gy > max || dims.batch > max {
            return Err(GpuError::TooLarge(format!("dispatch {gx}x{gy}x{} exceeds {max}", dims.batch)));
        }
        let params = dims.params(offsets.0, offsets.1, offsets.2);
        let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("matmul-params"),
            contents: bytemuck::cast_slice(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let bind = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("matmul"),
            layout: &self.matmul.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: a.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: b.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: c.as_entire_binding() },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("matmul"), timestamp_writes: None });
        pass.set_pipeline(&self.matmul);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(gx as u32, gy as u32, dims.batch as u32);
        Ok(())
    }

    /// Returns `slot`'s buffer, recreating it if it holds fewer than `bytes` bytes.
    fn ensure(&self, slot: &mut Option<wgpu::Buffer>, bytes: u64, usage: wgpu::BufferUsages, label: &str) -> Result<wgpu::Buffer, GpuError> {
        let bytes = bytes.max(4);
        if let Some(buf) = slot {
            if buf.size() >= bytes {
                return Ok(buf.clone());
            }
        }
        // Round up to limit re-allocation churn, but never past the device limit.
        let size = bytes.next_power_of_two().min(self.max_buffer_bytes()).max(bytes);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false });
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
        self.read_staging(&sb, &mut c[..c_len])
    }

    /// Maps `staging`, copies its first `out.len()` floats into `out`, and unmaps it.
    fn read_staging(&self, staging: &wgpu::Buffer, out: &mut [f32]) -> Result<(), GpuError> {
        let bytes = out.len() as u64 * 4;
        let (tx, rx) = std::sync::mpsc::channel();
        staging.map_async(wgpu::MapMode::Read, 0..bytes, move |r| {
            let _ = tx.send(r);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| GpuError::Device(format!("poll: {e}")))?;
        rx.recv()
            .map_err(|e| GpuError::Device(format!("map callback dropped: {e}")))?
            .map_err(|e| GpuError::Device(format!("map: {e}")))?;
        {
            let view = staging.get_mapped_range(0..bytes).map_err(|e| GpuError::Device(format!("mapped range: {e}")))?;
            out.copy_from_slice(bytemuck::cast_slice(&view));
        }
        staging.unmap();
        Ok(())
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
                eprintln!("skipping GPU tests: {e}");
                None
            }
        })
        .as_ref()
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
                        let av = if d.a_trans { a[bi * d.m * d.k + p * d.m + i] } else { a[bi * d.m * d.k + i * d.k + p] };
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
            check(MatmulDims::single(37, 29, 41, at, bt, false));
        }
        check(MatmulDims::single(20, 30, 10, false, false, true));
        check(MatmulDims { batch: 6, m: 33, k: 16, n: 70, a_trans: false, b_trans: true, b_shared: false, accumulate: false });
        check(MatmulDims { batch: 3, m: 10, k: 12, n: 14, a_trans: true, b_trans: false, b_shared: true, accumulate: true });
    }

    #[test]
    fn matmul_zero_inner_dimension() {
        let Some(ctx) = gpu() else { return };
        let mut c = vec![5.0; 6];
        ctx.matmul(&MatmulDims::single(2, 0, 3, false, false, false), &[], &[], &mut c).unwrap();
        assert_eq!(c, vec![0.0; 6]);
    }

    #[test]
    fn software_adapters_are_rejected() {
        use wgpu::{Backend, DeviceType};
        assert_eq!(adapter_score(DeviceType::Cpu, Backend::Vulkan), None);
        let discrete = adapter_score(DeviceType::DiscreteGpu, Backend::Vulkan).unwrap();
        let integrated = adapter_score(DeviceType::IntegratedGpu, Backend::Vulkan).unwrap();
        assert!(discrete > integrated);
        assert!(integrated > adapter_score(DeviceType::IntegratedGpu, Backend::Gl).unwrap());
    }
}
