//! # ferrum-tensor
//!
//! Strided `f32` tensors with a reverse-mode automatic differentiation engine.
//!
//! * [`Tensor`] is a cheap-to-clone handle (`Arc<RwLock<TensorInner>>`).
//! * Ops record a [`BackwardOp`] when gradient recording is enabled and an input
//!   requires gradients; [`Tensor::backward`] replays them in reverse topological order.
//! * [`no_grad`] disables graph construction on the current thread (RAII guard).
//! * [`kernels`] exposes allocation-free slice kernels shared with the inference path.
//!
//! See `docs/03-tensor-autograd.md` for the design.

use std::cell::Cell;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

// ---------------------------------------------------------------------------------------------
// Raw kernels
// ---------------------------------------------------------------------------------------------

/// Allocation-free numeric kernels on plain slices.
pub mod kernels {
    use crate::device::{self, Device};
    use ferrum_gpu::MatmulDims;

    /// `C = op(A) · op(B)` (or `C += …` when `accumulate`), all row-major.
    ///
    /// `op(A)` is `[m, k]`: `a` is stored `[m, k]`, or `[k, m]` when `a_trans`.
    /// `op(B)` is `[k, n]`: `b` is stored `[k, n]`, or `[n, k]` when `b_trans`.
    /// `c` is `[m, n]`.
    ///
    /// Runs on the GPU when the current [`Device`] is the GPU, and on the CPU only when no
    /// GPU can be used (none present, CPU forced, or the GPU rejected the operation).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        a_trans: bool,
        b: &[f32],
        b_trans: bool,
        c: &mut [f32],
        accumulate: bool,
    ) {
        let dims = MatmulDims::single(m, k, n, a_trans, b_trans, accumulate);
        if try_gpu(&dims, a, b, c) {
            return;
        }
        gemm_cpu(m, k, n, a, a_trans, b, b_trans, c, accumulate);
    }

    /// `batch` independent products over contiguous batch elements:
    /// `A` is `[batch, m, k]` (or `[batch, k, m]`), `B` is `[batch, k, n]` (or `[batch, n, k]`),
    /// `C` is `[batch, m, n]`. One GPU dispatch covers all batch elements.
    #[allow(clippy::too_many_arguments)]
    pub fn batched_gemm(
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        a_trans: bool,
        b: &[f32],
        b_trans: bool,
        c: &mut [f32],
        accumulate: bool,
    ) {
        let dims = MatmulDims { batch, m, k, n, a_trans, b_trans, b_shared: false, accumulate };
        if try_gpu(&dims, a, b, c) {
            return;
        }
        let (sa, sb, sc) = (m * k, k * n, m * n);
        for i in 0..batch {
            gemm_cpu(m, k, n, &a[i * sa..], a_trans, &b[i * sb..], b_trans, &mut c[i * sc..], accumulate);
        }
    }

    /// Gradients of `C[rows, n] = A[rows, k] · B[k, n]`: `ga = G · Bᵀ` and `gb = Aᵀ · G`, for
    /// whichever is requested. On the GPU both run in one submission that uploads `G` once.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_backward(
        rows: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
        g: &[f32],
        mut ga: Option<&mut [f32]>,
        mut gb: Option<&mut [f32]>,
    ) {
        if device::current() == Device::Gpu {
            if let Some(gpu) = device::gpu() {
                match gpu.linear_backward(rows, k, n, a, b, g, ga.as_deref_mut(), gb.as_deref_mut()) {
                    Ok(()) => return,
                    Err(e) => device::warn_fallback(&e),
                }
            }
        }
        if let Some(ga) = ga {
            gemm_cpu(rows, n, k, g, false, b, true, ga, false);
        }
        if let Some(gb) = gb {
            gemm_cpu(k, rows, n, a, true, g, false, gb, false);
        }
    }

    /// Runs `dims` on the GPU if that is the current device; `false` means "use the CPU".
    fn try_gpu(dims: &MatmulDims, a: &[f32], b: &[f32], c: &mut [f32]) -> bool {
        if device::current() != Device::Gpu {
            return false;
        }
        let Some(gpu) = device::gpu() else { return false };
        match gpu.matmul(dims, a, b, c) {
            Ok(()) => true,
            Err(e) => {
                device::warn_fallback(&e);
                false
            }
        }
    }

    /// CPU implementation of [`gemm`] (SGEMM via `matrixmultiply`, GEMV for single rows).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_cpu(
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        a_trans: bool,
        b: &[f32],
        b_trans: bool,
        c: &mut [f32],
        accumulate: bool,
    ) {
        assert!(a.len() >= m * k, "gemm: A has {} elements, need {}", a.len(), m * k);
        assert!(b.len() >= k * n, "gemm: B has {} elements, need {}", b.len(), k * n);
        assert!(c.len() >= m * n, "gemm: C has {} elements, need {}", c.len(), m * n);
        if m == 0 || n == 0 {
            return;
        }
        if k == 0 {
            if !accumulate {
                c[..m * n].fill(0.0);
            }
            return;
        }
        if m == 1 {
            // Row-vector product (the decode hot path). SGEMM allocates packing buffers on
            // every call, so a single row is handled here without touching the heap. A 1×k
            // matrix has the same layout whether or not it is transposed.
            gemv_row(k, n, &a[..k], b, b_trans, &mut c[..n], accumulate);
            return;
        }
        if m <= GEMV_ROWS_MAX && !a_trans && !b_trans && k * n >= GEMV_ROWS_MIN_WEIGHTS {
            gemv_rows(m, k, n, a, b, c, accumulate);
            return;
        }
        let (rsa, csa) = if a_trans { (1, m as isize) } else { (k as isize, 1) };
        let (rsb, csb) = if b_trans { (1, k as isize) } else { (n as isize, 1) };
        let beta = if accumulate { 1.0 } else { 0.0 };
        // SAFETY: the asserts above guarantee every index SGEMM touches, derived from
        // (m, k, n) and the row/column strides, lies within the three slices.
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                n,
                1.0,
                a.as_ptr(),
                rsa,
                csa,
                b.as_ptr(),
                rsb,
                csb,
                beta,
                c.as_mut_ptr(),
                n as isize,
                1,
            );
        }
    }

    /// Most rows that [`gemv_rows`] takes.
    const GEMV_ROWS_MAX: usize = 8;

    /// Fewest elements of `B` for [`gemv_rows`]: SGEMM is as good while `B` fits in the cache.
    const GEMV_ROWS_MIN_WEIGHTS: usize = 1 << 16;

    /// `C = A · B` for a few rows. Streams `B` from memory once and uses each of its rows for
    /// every row of `A`. SGEMM would first copy all of `B` into its packed layout, which
    /// costs more than the product itself when there are so few rows to share it.
    fn gemv_rows(m: usize, k: usize, n: usize, a: &[f32], b: &[f32], c: &mut [f32], accumulate: bool) {
        if !accumulate {
            c[..m * n].fill(0.0);
        }
        for (p, row) in b.chunks_exact(n).take(k).enumerate() {
            for (i, ci) in c.chunks_exact_mut(n).take(m).enumerate() {
                let x = a[i * k + p];
                ci.iter_mut().zip(row).for_each(|(cj, &w)| *cj += x * w);
            }
        }
    }

    /// `c = x · op(B)` for a single row `x` (`[k]`), allocation-free.
    fn gemv_row(k: usize, n: usize, x: &[f32], b: &[f32], b_trans: bool, c: &mut [f32], accumulate: bool) {
        if !accumulate {
            c.fill(0.0);
        }
        if b_trans {
            // B stored [n, k]: each output is a contiguous dot product.
            for (j, cj) in c.iter_mut().enumerate() {
                let row = &b[j * k..(j + 1) * k];
                *cj += row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
            }
        } else {
            // B stored [k, n]: accumulate scaled rows (streams B once, vectorises well).
            for (p, &xp) in x.iter().enumerate() {
                if xp == 0.0 {
                    continue;
                }
                let row = &b[p * n..(p + 1) * n];
                c.iter_mut().zip(row).for_each(|(cj, &w)| *cj += xp * w);
            }
        }
    }

    /// Logistic sigmoid `1 / (1 + e^{-x})`.
    #[inline]
    pub fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    /// SiLU / swish: `x · σ(x)`.
    #[inline]
    pub fn silu(x: f32) -> f32 {
        x * sigmoid(x)
    }

    /// Numerically stable in-place softmax (max-shifted).
    pub fn softmax_inplace(row: &mut [f32]) {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    /// `log Σ exp(row)`, computed stably. The sum is in f64: over a vocabulary of 150,000, most
    /// terms are so small that an f32 sum loses part of them.
    pub fn log_sum_exp(row: &[f32]) -> f32 {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f64 = row.iter().map(|&v| (v - max).exp() as f64).sum();
        max + sum.ln() as f32
    }

    /// Row-major contiguous strides for `shape`.
    pub fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
        let mut strides = vec![1; shape.len()];
        for d in (0..shape.len().saturating_sub(1)).rev() {
            strides[d] = strides[d + 1] * shape[d + 1];
        }
        strides
    }
}

// ---------------------------------------------------------------------------------------------
// Compute device
// ---------------------------------------------------------------------------------------------

/// Selection of the compute device for heavy kernels (matrix products).
///
/// The default preference is [`DevicePreference::Auto`](device::DevicePreference::Auto): use the GPU whenever a hardware
/// adapter can be opened, and the CPU only when it cannot. `FERRUM_DEVICE=cpu|gpu|auto`
/// or [`set_preference`](device::set_preference) change it before first use.
pub mod device {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
    use std::sync::OnceLock;

    use ferrum_gpu::{GpuContext, GpuError};

    /// Where a kernel runs.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Device {
        /// Native CPU kernels.
        Cpu,
        /// wgpu compute shaders.
        Gpu,
    }

    /// User preference for the default device.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DevicePreference {
        /// GPU if available, otherwise CPU.
        Auto,
        /// Always CPU.
        Cpu,
        /// GPU required (callers should treat unavailability as an error).
        Gpu,
    }

    impl std::str::FromStr for DevicePreference {
        type Err = String;
        fn from_str(s: &str) -> Result<Self, String> {
            match s.to_ascii_lowercase().as_str() {
                "auto" => Ok(Self::Auto),
                "cpu" => Ok(Self::Cpu),
                "gpu" => Ok(Self::Gpu),
                other => Err(format!("unknown device `{other}` (expected auto, cpu or gpu)")),
            }
        }
    }

    const UNSET: u8 = u8::MAX;
    static PREFERENCE: AtomicU8 = AtomicU8::new(UNSET);
    static GPU: OnceLock<Result<GpuContext, GpuError>> = OnceLock::new();
    static WARNED: AtomicBool = AtomicBool::new(false);

    thread_local! {
        static OVERRIDE: Cell<Option<Device>> = const { Cell::new(None) };
    }

    fn encode(p: DevicePreference) -> u8 {
        match p {
            DevicePreference::Auto => 0,
            DevicePreference::Cpu => 1,
            DevicePreference::Gpu => 2,
        }
    }

    /// The process-wide preference (from `FERRUM_DEVICE` unless set explicitly).
    pub fn preference() -> DevicePreference {
        match PREFERENCE.load(Ordering::Relaxed) {
            0 => DevicePreference::Auto,
            1 => DevicePreference::Cpu,
            2 => DevicePreference::Gpu,
            _ => {
                let p =
                    std::env::var("FERRUM_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(DevicePreference::Auto);
                PREFERENCE.store(encode(p), Ordering::Relaxed);
                p
            }
        }
    }

    /// Sets the process-wide preference.
    pub fn set_preference(p: DevicePreference) {
        PREFERENCE.store(encode(p), Ordering::Relaxed);
    }

    /// The GPU context, opened on first use. `None` if the CPU is forced or no GPU works.
    pub fn gpu() -> Option<&'static GpuContext> {
        if preference() == DevicePreference::Cpu {
            return None;
        }
        GPU.get_or_init(GpuContext::new).as_ref().ok()
    }

    /// Why the GPU is not available (if it is not).
    pub fn gpu_unavailable_reason() -> Option<String> {
        if preference() == DevicePreference::Cpu {
            return Some("CPU forced by preference".into());
        }
        GPU.get_or_init(GpuContext::new).as_ref().err().map(ToString::to_string)
    }

    /// The device kernels on this thread run on right now.
    pub fn current() -> Device {
        if let Some(d) = OVERRIDE.with(Cell::get) {
            return if d == Device::Gpu && gpu().is_none() { Device::Cpu } else { d };
        }
        if gpu().is_some() {
            Device::Gpu
        } else {
            Device::Cpu
        }
    }

    /// Runs `f` with kernels on this thread pinned to `device` (GPU degrades to CPU if absent).
    pub fn with_device<R>(device: Device, f: impl FnOnce() -> R) -> R {
        struct Restore(Option<Device>);
        impl Drop for Restore {
            fn drop(&mut self) {
                OVERRIDE.with(|o| o.set(self.0));
            }
        }
        let _restore = Restore(OVERRIDE.with(|o| o.replace(Some(device))));
        f()
    }

    /// One-line description of the active device.
    pub fn describe() -> String {
        match (current(), gpu()) {
            (Device::Gpu, Some(g)) => format!("GPU: {}", g.description()),
            _ => format!("CPU ({})", gpu_unavailable_reason().unwrap_or_else(|| "pinned to CPU".into())),
        }
    }

    /// For tests that exercise the GPU: `true` if a GPU can be used. Otherwise prints why the
    /// GPU part of `what` is skipped and returns `false` — or panics if the environment
    /// variable `FERRUM_REQUIRE_GPU` is set (to anything but `0`), so CI machines that are
    /// meant to have a GPU cannot pass by silently testing the CPU twice.
    pub fn gpu_for_test(what: &str) -> bool {
        if gpu().is_some() {
            return true;
        }
        let reason = gpu_unavailable_reason().unwrap_or_default();
        if std::env::var("FERRUM_REQUIRE_GPU").is_ok_and(|v| !v.is_empty() && v != "0") {
            panic!("FERRUM_REQUIRE_GPU is set but the GPU is unavailable for {what}: {reason}");
        }
        eprintln!("skipping GPU part of {what}: {reason}");
        false
    }

    /// Reports (once per process) that an operation fell back from GPU to CPU.
    pub(crate) fn warn_fallback(e: &GpuError) {
        if !WARNED.swap(true, Ordering::Relaxed) {
            eprintln!("ferrum: {e}; running this operation on the CPU instead");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Gradient mode
// ---------------------------------------------------------------------------------------------

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Whether ops on this thread currently record backward graph nodes.
pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(Cell::get)
}

/// RAII guard returned by [`no_grad`]; restores the previous mode when dropped.
#[must_use = "gradient recording is re-enabled as soon as the guard is dropped"]
pub struct NoGradGuard {
    previous: bool,
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|g| g.set(self.previous));
    }
}

/// Disables graph construction on the current thread until the guard is dropped.
pub fn no_grad() -> NoGradGuard {
    let previous = GRAD_ENABLED.with(|g| g.replace(false));
    NoGradGuard { previous }
}

// ---------------------------------------------------------------------------------------------
// Tensor
// ---------------------------------------------------------------------------------------------

/// Backward closure: given `∂L/∂output` and the op's inputs, returns `∂L/∂input` per input
/// (`None` when an input needs no gradient).
pub type BackwardFn = dyn Fn(&[f32], &[Tensor]) -> Vec<Option<Vec<f32>>> + Send + Sync;

/// A recorded operation: its inputs and how to propagate gradients to them.
pub struct BackwardOp {
    /// Op name, for debugging.
    pub name: &'static str,
    /// Tensors this output was computed from.
    pub inputs: Vec<Tensor>,
    /// Analytical gradient closure.
    pub backward: Box<BackwardFn>,
}

/// Storage and autograd state behind a [`Tensor`] handle.
pub struct TensorInner {
    /// Shared so shape-only ops (`reshape`, `detach`) need no copy. Writers go through
    /// `Arc::make_mut`, which copies first if another tensor still shares the buffer.
    data: Arc<Vec<f32>>,
    grad: Option<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    requires_grad: bool,
    op: Option<Arc<BackwardOp>>,
}

impl Drop for TensorInner {
    /// Dismantles the graph iteratively. The default recursive drop of a long
    /// `op → inputs → op → …` chain would overflow the stack.
    fn drop(&mut self) {
        let Some(op) = self.op.take() else { return };
        let mut pending = vec![op];
        while let Some(op) = pending.pop() {
            // Only nodes we hold the last reference to are dismantled here; shared ones
            // stay alive for their other owners.
            let Ok(BackwardOp { inputs, .. }) = Arc::try_unwrap(op) else { continue };
            for input in inputs {
                if let Ok(lock) = Arc::try_unwrap(input.0) {
                    let mut inner = lock.into_inner().unwrap_or_else(|e| e.into_inner());
                    if let Some(next) = inner.op.take() {
                        pending.push(next);
                    }
                }
            }
        }
    }
}

/// Reference-counted, lock-protected n-dimensional `f32` tensor.
#[derive(Clone)]
pub struct Tensor(Arc<RwLock<TensorInner>>);

/// Read guard dereferencing to a tensor's data slice.
pub struct DataRef<'a>(RwLockReadGuard<'a, TensorInner>);

impl Deref for DataRef<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.0.data.as_slice()
    }
}

/// Write guard dereferencing to a tensor's mutable data slice.
pub struct DataMut<'a>(RwLockWriteGuard<'a, TensorInner>);

impl Deref for DataMut<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        self.0.data.as_slice()
    }
}

impl DerefMut for DataMut<'_> {
    fn deref_mut(&mut self) -> &mut [f32] {
        Arc::make_mut(&mut self.0.data).as_mut_slice()
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let inner = self.read();
        let preview: Vec<f32> = inner.data.iter().take(8).copied().collect();
        f.debug_struct("Tensor")
            .field("shape", &inner.shape)
            .field("requires_grad", &inner.requires_grad)
            .field("op", &inner.op.as_ref().map(|o| o.name))
            .field("data[..8]", &preview)
            .finish()
    }
}

impl Tensor {
    // ----- construction -----------------------------------------------------------------------

    /// Creates a leaf tensor from row-major `data`. Panics if `data.len() != Π shape`.
    pub fn new(data: Vec<f32>, shape: &[usize]) -> Self {
        Self::from_storage(Arc::new(data), shape)
    }

    /// A leaf over (possibly shared) storage.
    fn from_storage(data: Arc<Vec<f32>>, shape: &[usize]) -> Self {
        let numel: usize = shape.iter().product();
        assert_eq!(data.len(), numel, "data length {} does not match shape {:?}", data.len(), shape);
        Self(Arc::new(RwLock::new(TensorInner {
            data,
            grad: None,
            shape: shape.to_vec(),
            strides: kernels::contiguous_strides(shape),
            requires_grad: false,
            op: None,
        })))
    }

    /// A tensor filled with `value`.
    pub fn full(shape: &[usize], value: f32) -> Self {
        Self::new(vec![value; shape.iter().product()], shape)
    }

    /// A tensor of zeros.
    pub fn zeros(shape: &[usize]) -> Self {
        Self::full(shape, 0.0)
    }

    /// A tensor of ones.
    pub fn ones(shape: &[usize]) -> Self {
        Self::full(shape, 1.0)
    }

    /// A 0-dimensional (scalar) tensor.
    pub fn scalar(value: f32) -> Self {
        Self::new(vec![value], &[])
    }

    /// A tensor whose `i`-th (flat, row-major) element is `f(i)`.
    pub fn from_fn(shape: &[usize], f: impl FnMut(usize) -> f32) -> Self {
        Self::new((0..shape.iter().product()).map(f).collect(), shape)
    }

    /// Builder: marks this leaf as requiring gradients.
    pub fn requires_grad(self, flag: bool) -> Self {
        self.write().requires_grad = flag;
        self
    }

    /// Sets the `requires_grad` flag in place.
    pub fn set_requires_grad(&self, flag: bool) {
        self.write().requires_grad = flag;
    }

    // ----- inspection -------------------------------------------------------------------------

    fn read(&self) -> RwLockReadGuard<'_, TensorInner> {
        self.0.read().expect("tensor lock poisoned")
    }

    fn write(&self) -> RwLockWriteGuard<'_, TensorInner> {
        self.0.write().expect("tensor lock poisoned")
    }

    /// The tensor's shape.
    pub fn shape(&self) -> Vec<usize> {
        self.read().shape.clone()
    }

    /// Element strides (row-major contiguous for every stored tensor).
    pub fn strides(&self) -> Vec<usize> {
        self.read().strides.clone()
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        self.read().shape.len()
    }

    /// Total number of elements.
    pub fn numel(&self) -> usize {
        self.read().data.len()
    }

    /// Whether gradients flow to (or through) this tensor.
    pub fn is_requires_grad(&self) -> bool {
        self.read().requires_grad
    }

    /// `true` if this tensor was not produced by a recorded op.
    pub fn is_leaf(&self) -> bool {
        self.read().op.is_none()
    }

    /// Name of the op that produced this tensor, if any.
    pub fn op_name(&self) -> Option<&'static str> {
        self.read().op.as_ref().map(|o| o.name)
    }

    /// Borrows the data immutably (holds a read lock while alive).
    pub fn data(&self) -> DataRef<'_> {
        DataRef(self.read())
    }

    /// Borrows the data mutably (holds a write lock while alive).
    pub fn data_mut(&self) -> DataMut<'_> {
        DataMut(self.write())
    }

    /// Copies the data out.
    pub fn to_vec(&self) -> Vec<f32> {
        self.read().data.to_vec()
    }

    /// The single value of a one-element tensor.
    pub fn item(&self) -> f32 {
        let inner = self.read();
        assert_eq!(inner.data.len(), 1, "item() on tensor with shape {:?}", inner.shape);
        inner.data[0]
    }

    /// A copy of the accumulated gradient, if any.
    pub fn grad(&self) -> Option<Vec<f32>> {
        self.read().grad.clone()
    }

    /// Clears the accumulated gradient.
    pub fn zero_grad(&self) {
        self.write().grad = None;
    }

    /// Runs `f` with mutable access to the data and the gradient (if any), under one lock.
    /// Used by optimizers and gradient clipping to update parameters in place.
    pub fn with_data_and_grad_mut<R>(&self, f: impl FnOnce(&mut [f32], Option<&mut [f32]>) -> R) -> R {
        let mut inner = self.write();
        let TensorInner { data, grad, .. } = &mut *inner;
        f(Arc::make_mut(data).as_mut_slice(), grad.as_deref_mut())
    }

    /// Overwrites the data with `values` (same length), keeping shape and graph state.
    pub fn copy_from_slice(&self, values: &[f32]) {
        Arc::make_mut(&mut self.write().data).copy_from_slice(values);
    }

    /// A new leaf sharing no graph history. The data buffer is shared copy-on-write, so
    /// writing to either tensor later never affects the other.
    pub fn detach(&self) -> Tensor {
        let inner = self.read();
        Tensor::from_storage(inner.data.clone(), &inner.shape)
    }

    /// `true` if both tensors currently share one data buffer (see [`Tensor::reshape`]).
    pub fn shares_storage_with(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.read().data, &other.read().data)
    }

    /// `true` if both handles refer to the same tensor node.
    pub fn ptr_eq(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn node_id(&self) -> usize {
        Arc::as_ptr(&self.0) as usize
    }

    // ----- autograd ---------------------------------------------------------------------------

    /// Creates the output of an op. The backward closure is recorded only if gradient
    /// recording is enabled and at least one input requires gradients.
    ///
    /// This is the extension point for fused kernels in downstream crates (RMSNorm, RoPE,
    /// cross-entropy): `backward(grad_out, inputs)` must return one entry per input.
    pub fn from_op(
        data: Vec<f32>,
        shape: &[usize],
        inputs: Vec<Tensor>,
        name: &'static str,
        backward: impl Fn(&[f32], &[Tensor]) -> Vec<Option<Vec<f32>>> + Send + Sync + 'static,
    ) -> Tensor {
        Self::from_op_storage(Arc::new(data), shape, inputs, name, backward)
    }

    fn from_op_storage(
        data: Arc<Vec<f32>>,
        shape: &[usize],
        inputs: Vec<Tensor>,
        name: &'static str,
        backward: impl Fn(&[f32], &[Tensor]) -> Vec<Option<Vec<f32>>> + Send + Sync + 'static,
    ) -> Tensor {
        let out = Tensor::from_storage(data, shape);
        if is_grad_enabled() && inputs.iter().any(Tensor::is_requires_grad) {
            let mut inner = out.write();
            inner.requires_grad = true;
            inner.op = Some(Arc::new(BackwardOp { name, inputs, backward: Box::new(backward) }));
        }
        out
    }

    /// Adds `g` into this tensor's gradient buffer, or makes it the buffer if there is none.
    fn accumulate_grad(&self, g: Vec<f32>) {
        let mut inner = self.write();
        if !inner.requires_grad {
            return;
        }
        assert_eq!(g.len(), inner.data.len(), "gradient length mismatch for shape {:?}", inner.shape);
        match &mut inner.grad {
            Some(existing) => for_each_row_pair_mut(existing, &g, PARALLEL_CHUNK, |e, g| {
                e.iter_mut().zip(g).for_each(|(e, v)| *e += v);
            }),
            slot @ None => *slot = Some(g),
        }
    }

    /// Nodes reachable from `self` through grad-requiring inputs, in post-order
    /// (every node appears after all of its inputs).
    fn topo_order(&self) -> Vec<Tensor> {
        let mut visited = std::collections::HashSet::new();
        let mut order = Vec::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((node, expanded)) = stack.pop() {
            if expanded {
                order.push(node);
                continue;
            }
            if !visited.insert(node.node_id()) {
                continue;
            }
            let op = node.read().op.clone();
            stack.push((node, true));
            if let Some(op) = op {
                for input in &op.inputs {
                    if input.is_requires_grad() && !visited.contains(&input.node_id()) {
                        stack.push((input.clone(), false));
                    }
                }
            }
        }
        order
    }

    /// Back-propagates from this tensor, seeding `∂self/∂self = 1`.
    ///
    /// Gradients accumulate (`+=`) into every reachable tensor with `requires_grad`, so
    /// values used by several consumers (residual branches) receive the sum of all paths.
    /// Intermediate gradients are released once propagated; leaf gradients persist until
    /// [`Tensor::zero_grad`].
    pub fn backward(&self) {
        assert!(self.is_requires_grad(), "backward() called on a tensor that does not require grad");
        let order = self.topo_order();
        self.accumulate_grad(vec![1.0; self.numel()]);
        for node in order.iter().rev() {
            let (grad, op) = {
                let mut inner = node.write();
                match inner.op.clone() {
                    Some(op) => (inner.grad.take(), op),
                    None => continue,
                }
            };
            let Some(grad) = grad else { continue };
            let input_grads = (op.backward)(&grad, &op.inputs);
            assert_eq!(input_grads.len(), op.inputs.len(), "op `{}` returned wrong number of grads", op.name);
            for (input, g) in op.inputs.iter().zip(input_grads) {
                if let Some(g) = g {
                    input.accumulate_grad(g);
                }
            }
        }
    }

    // ----- broadcasting binary ops ------------------------------------------------------------

    /// Element-wise `self + other` with NumPy broadcasting.
    pub fn add(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryKind::Add)
    }

    /// Element-wise `self − other` with NumPy broadcasting.
    pub fn sub(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryKind::Sub)
    }

    /// Element-wise `self ⊙ other` with NumPy broadcasting.
    pub fn mul(&self, other: &Tensor) -> Tensor {
        self.binary(other, BinaryKind::Mul)
    }

    fn binary(&self, other: &Tensor, kind: BinaryKind) -> Tensor {
        let (a_shape, b_shape) = (self.shape(), other.shape());
        let bc = Broadcast::new(&a_shape, &b_shape);
        let mut out = vec![0.0; bc.numel()];
        {
            let (a, b) = (self.data(), other.data());
            if a_shape == b_shape {
                out.copy_from_slice(&a);
                for_each_row_pair_mut(&mut out, &b, PARALLEL_CHUNK, |o, b| {
                    o.iter_mut().zip(b).for_each(|(o, &y)| *o = kind.apply(*o, y));
                });
            } else {
                bc.for_each(|o, ia, ib| out[o] = kind.apply(a[ia], b[ib]));
            }
        }
        let out_shape = bc.out_shape.clone();
        let (a_len, b_len) = (self.numel(), other.numel());
        Tensor::from_op(out, &out_shape, vec![self.clone(), other.clone()], kind.name(), move |g, inputs| {
            let (a_t, b_t) = (&inputs[0], &inputs[1]);
            let need_a = a_t.is_requires_grad();
            let need_b = b_t.is_requires_grad();
            if kind == BinaryKind::Add && a_len == g.len() && b_len == g.len() {
                return vec![need_a.then(|| g.to_vec()), need_b.then(|| g.to_vec())];
            }
            let mut ga = need_a.then(|| vec![0.0; a_len]);
            let mut gb = need_b.then(|| vec![0.0; b_len]);
            match kind {
                BinaryKind::Add | BinaryKind::Sub => {
                    let sign_b = if kind == BinaryKind::Sub { -1.0 } else { 1.0 };
                    bc.for_each(|o, ia, ib| {
                        if let Some(ga) = ga.as_mut() {
                            ga[ia] += g[o];
                        }
                        if let Some(gb) = gb.as_mut() {
                            gb[ib] += sign_b * g[o];
                        }
                    });
                }
                BinaryKind::Mul => {
                    let (a, b) = (a_t.data(), b_t.data());
                    bc.for_each(|o, ia, ib| {
                        if let Some(ga) = ga.as_mut() {
                            ga[ia] += g[o] * b[ib];
                        }
                        if let Some(gb) = gb.as_mut() {
                            gb[ib] += g[o] * a[ia];
                        }
                    });
                }
            }
            vec![ga, gb]
        })
    }

    // ----- matrix multiplication --------------------------------------------------------------

    /// Matrix product over the last two dimensions.
    ///
    /// * `[M, K] @ [K, N] -> [M, N]`
    /// * `[..., M, K] @ [K, N] -> [..., M, N]` (shared right-hand side, e.g. a weight matrix)
    /// * `[..., M, K] @ [..., K, N] -> [..., M, N]` (batched; leading dimensions must match)
    pub fn matmul(&self, other: &Tensor) -> Tensor {
        let (a_shape, b_shape) = (self.shape(), other.shape());
        assert!(a_shape.len() >= 2, "matmul: lhs must be at least 2-D, got {a_shape:?}");
        assert!(b_shape.len() >= 2, "matmul: rhs must be at least 2-D, got {b_shape:?}");
        let (m, k) = (a_shape[a_shape.len() - 2], a_shape[a_shape.len() - 1]);
        let (k2, n) = (b_shape[b_shape.len() - 2], b_shape[b_shape.len() - 1]);
        assert_eq!(k, k2, "matmul: inner dimensions differ ({a_shape:?} @ {b_shape:?})");

        let mut out_shape = a_shape[..a_shape.len() - 2].to_vec();
        out_shape.extend([m, n]);

        if b_shape.len() == 2 {
            // Shared RHS: view lhs as one tall [rows, K] matrix -> a single SGEMM.
            let rows: usize = a_shape[..a_shape.len() - 1].iter().product();
            let mut out = vec![0.0; rows * n];
            kernels::gemm(rows, k, n, &self.data(), false, &other.data(), false, &mut out, false);
            return Tensor::from_op(out, &out_shape, vec![self.clone(), other.clone()], "matmul", move |g, inputs| {
                let (a_t, b_t) = (&inputs[0], &inputs[1]);
                let mut ga = a_t.is_requires_grad().then(|| vec![0.0; rows * k]);
                let mut gb = b_t.is_requires_grad().then(|| vec![0.0; k * n]);
                let (a, b) = (a_t.data(), b_t.data());
                kernels::linear_backward(rows, k, n, &a, &b, g, ga.as_deref_mut(), gb.as_deref_mut());
                vec![ga, gb]
            });
        }

        assert_eq!(
            a_shape[..a_shape.len() - 2],
            b_shape[..b_shape.len() - 2],
            "matmul: batch dimensions differ ({a_shape:?} @ {b_shape:?})"
        );
        let batch: usize = a_shape[..a_shape.len() - 2].iter().product();
        let (sa, sb, sc) = (m * k, k * n, m * n);
        let mut out = vec![0.0; batch * sc];
        {
            let (a, b) = (self.data(), other.data());
            kernels::batched_gemm(batch, m, k, n, &a, false, &b, false, &mut out, false);
        }
        Tensor::from_op(out, &out_shape, vec![self.clone(), other.clone()], "batched_matmul", move |g, inputs| {
            let (a_t, b_t) = (&inputs[0], &inputs[1]);
            let ga = a_t.is_requires_grad().then(|| {
                let b = b_t.data();
                let mut ga = vec![0.0; batch * sa];
                kernels::batched_gemm(batch, m, n, k, g, false, &b, true, &mut ga, false);
                ga
            });
            let gb = b_t.is_requires_grad().then(|| {
                let a = a_t.data();
                let mut gb = vec![0.0; batch * sb];
                kernels::batched_gemm(batch, k, m, n, &a, true, g, false, &mut gb, false);
                gb
            });
            vec![ga, gb]
        })
    }

    // ----- activations ------------------------------------------------------------------------

    /// SiLU / swish activation `x · σ(x)`.
    pub fn silu(&self) -> Tensor {
        let (data, shape) = {
            let inner = self.read();
            (inner.data.iter().map(|&x| kernels::silu(x)).collect(), inner.shape.clone())
        };
        Tensor::from_op(data, &shape, vec![self.clone()], "silu", |g, inputs| {
            let x = inputs[0].data();
            let gx = g
                .iter()
                .zip(x.iter())
                .map(|(&gi, &xi)| {
                    let s = kernels::sigmoid(xi);
                    gi * s * (1.0 + xi * (1.0 - s))
                })
                .collect();
            vec![Some(gx)]
        })
    }

    /// Softmax over the last dimension (max-shifted for numerical stability).
    pub fn softmax(&self) -> Tensor {
        let shape = self.shape();
        let cols = *shape.last().expect("softmax on a 0-D tensor");
        let mut y = self.to_vec();
        for_each_row_mut(&mut y, cols, kernels::softmax_inplace);
        let saved = y.clone();
        Tensor::from_op(y, &shape, vec![self.clone()], "softmax", move |g, _| {
            // gx = y ⊙ (g − Σ g ⊙ y), per row.
            let mut gx = g.to_vec();
            for_each_row_pair_mut(&mut gx, &saved, cols, |gr, yr| {
                let dot: f32 = gr.iter().zip(yr).map(|(a, b)| a * b).sum();
                for (gi, &yi) in gr.iter_mut().zip(yr) {
                    *gi = yi * (*gi - dot);
                }
            });
            vec![Some(gx)]
        })
    }

    /// Log-softmax over the last dimension: `x − max − log Σ exp(x − max)`.
    pub fn log_softmax(&self) -> Tensor {
        let shape = self.shape();
        let cols = *shape.last().expect("log_softmax on a 0-D tensor");
        let mut y = self.to_vec();
        for_each_row_mut(&mut y, cols, |row| {
            let lse = kernels::log_sum_exp(row);
            row.iter_mut().for_each(|v| *v -= lse);
        });
        let saved = y.clone();
        Tensor::from_op(y, &shape, vec![self.clone()], "log_softmax", move |g, _| {
            // gx = g − softmax(x) · Σ g, with softmax(x) = exp(y).
            let mut gx = g.to_vec();
            for_each_row_pair_mut(&mut gx, &saved, cols, |gr, yr| {
                let total: f32 = gr.iter().sum();
                for (gi, &yi) in gr.iter_mut().zip(yr) {
                    *gi -= yi.exp() * total;
                }
            });
            vec![Some(gx)]
        })
    }

    // ----- shape ops --------------------------------------------------------------------------

    /// Swaps dimensions `d0` and `d1` (result is materialised contiguously).
    pub fn transpose(&self, d0: usize, d1: usize) -> Tensor {
        let shape = self.shape();
        assert!(d0 < shape.len() && d1 < shape.len(), "transpose({d0}, {d1}) on shape {shape:?}");
        let mut out_shape = shape.clone();
        out_shape.swap(d0, d1);
        let out = permute_swap(&self.data(), &shape, d0, d1);
        let grad_shape = out_shape.clone();
        Tensor::from_op(out, &out_shape, vec![self.clone()], "transpose", move |g, _| {
            vec![Some(permute_swap(g, &grad_shape, d0, d1))]
        })
    }

    /// Reinterprets the data with a new shape of the same element count. Every stored
    /// tensor is row-major contiguous, so the result shares this tensor's buffer instead of
    /// copying it (copy-on-write if either is later modified in place).
    pub fn reshape(&self, shape: &[usize]) -> Tensor {
        let numel: usize = shape.iter().product();
        assert_eq!(numel, self.numel(), "reshape {:?} -> {:?} changes element count", self.shape(), shape);
        let storage = self.read().data.clone();
        Tensor::from_op_storage(storage, shape, vec![self.clone()], "reshape", |g, _| vec![Some(g.to_vec())])
    }

    /// Repeats every slice along `axis` `repeats` times consecutively
    /// (`[a, b] -> [a, a, b, b]` for `repeats = 2`). Used to expand KV heads in GQA.
    pub fn repeat_interleave(&self, axis: usize, repeats: usize) -> Tensor {
        let shape = self.shape();
        assert!(axis < shape.len(), "repeat_interleave axis {axis} out of range for {shape:?}");
        assert!(repeats >= 1, "repeat_interleave needs repeats >= 1");
        let outer: usize = shape[..axis].iter().product();
        let size = shape[axis];
        let inner: usize = shape[axis + 1..].iter().product();
        let mut out_shape = shape.clone();
        out_shape[axis] *= repeats;

        let mut out = Vec::with_capacity(self.numel() * repeats);
        {
            let x = self.data();
            for o in 0..outer {
                for s in 0..size {
                    let block = &x[(o * size + s) * inner..][..inner];
                    for _ in 0..repeats {
                        out.extend_from_slice(block);
                    }
                }
            }
        }
        Tensor::from_op(out, &out_shape, vec![self.clone()], "repeat_interleave", move |g, _| {
            let mut gx = vec![0.0; outer * size * inner];
            for o in 0..outer {
                for s in 0..size {
                    let dst = &mut gx[(o * size + s) * inner..][..inner];
                    for r in 0..repeats {
                        let src = &g[((o * size + s) * repeats + r) * inner..][..inner];
                        dst.iter_mut().zip(src).for_each(|(d, v)| *d += v);
                    }
                }
            }
            vec![Some(gx)]
        })
    }

    // ----- embedding --------------------------------------------------------------------------

    /// Gathers rows of `weights` (`[V, D]`) for `indices`, producing `[indices.len(), D]`.
    /// Backward scatter-adds into only the referenced rows.
    pub fn embedding_lookup(weights: &Tensor, indices: &[u32]) -> Tensor {
        let shape = weights.shape();
        assert_eq!(shape.len(), 2, "embedding weights must be [V, D], got {shape:?}");
        let (vocab, dim) = (shape[0], shape[1]);
        let mut out = Vec::with_capacity(indices.len() * dim);
        {
            let w = weights.data();
            for &id in indices {
                let id = id as usize;
                assert!(id < vocab, "token id {id} out of range for vocabulary of {vocab}");
                out.extend_from_slice(&w[id * dim..(id + 1) * dim]);
            }
        }
        let idx = indices.to_vec();
        Tensor::from_op(out, &[indices.len(), dim], vec![weights.clone()], "embedding_lookup", move |g, _| {
            let mut gw = vec![0.0; vocab * dim];
            for (t, &id) in idx.iter().enumerate() {
                let dst = &mut gw[id as usize * dim..][..dim];
                dst.iter_mut().zip(&g[t * dim..(t + 1) * dim]).for_each(|(d, v)| *d += v);
            }
            vec![Some(gw)]
        })
    }

    // ----- elementary ops ---------------------------------------------------------------------

    /// `s · self`.
    pub fn scale(&self, s: f32) -> Tensor {
        let (data, shape) = {
            let inner = self.read();
            (inner.data.iter().map(|v| v * s).collect(), inner.shape.clone())
        };
        Tensor::from_op(data, &shape, vec![self.clone()], "scale", move |g, _| {
            vec![Some(g.iter().map(|v| v * s).collect())]
        })
    }

    /// Sum of all elements (scalar).
    pub fn sum(&self) -> Tensor {
        let (total, n) = {
            let inner = self.read();
            (inner.data.iter().sum::<f32>(), inner.data.len())
        };
        Tensor::from_op(vec![total], &[], vec![self.clone()], "sum", move |g, _| vec![Some(vec![g[0]; n])])
    }

    /// Mean of all elements (scalar).
    pub fn mean(&self) -> Tensor {
        let (total, n) = {
            let inner = self.read();
            (inner.data.iter().sum::<f32>(), inner.data.len())
        };
        let inv = 1.0 / n as f32;
        Tensor::from_op(vec![total * inv], &[], vec![self.clone()], "mean", move |g, _| vec![Some(vec![g[0] * inv; n])])
    }
}

// ---------------------------------------------------------------------------------------------
// Row-parallel helpers
// ---------------------------------------------------------------------------------------------

/// Element count above which row-wise kernels are spread across Rayon workers.
const PARALLEL_ROWS_THRESHOLD: usize = 1 << 15;

/// Elements that a Rayon worker takes at once where rows do not matter.
const PARALLEL_CHUNK: usize = 1 << 14;

/// Applies `f` to every `cols`-wide row of `data`, in parallel for large inputs.
fn for_each_row_mut(data: &mut [f32], cols: usize, f: impl Fn(&mut [f32]) + Sync + Send) {
    use rayon::prelude::*;
    if cols == 0 {
        return;
    }
    if data.len() >= PARALLEL_ROWS_THRESHOLD {
        data.par_chunks_mut(cols).for_each(f);
    } else {
        data.chunks_mut(cols).for_each(f);
    }
}

/// Applies `f(row_of_a, row_of_b)` over matching rows, in parallel for large inputs.
fn for_each_row_pair_mut(a: &mut [f32], b: &[f32], cols: usize, f: impl Fn(&mut [f32], &[f32]) + Sync + Send) {
    use rayon::prelude::*;
    if cols == 0 {
        return;
    }
    if a.len() >= PARALLEL_ROWS_THRESHOLD {
        a.par_chunks_mut(cols).zip(b.par_chunks(cols)).for_each(|(x, y)| f(x, y));
    } else {
        a.chunks_mut(cols).zip(b.chunks(cols)).for_each(|(x, y)| f(x, y));
    }
}

// ---------------------------------------------------------------------------------------------
// Broadcasting
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BinaryKind {
    Add,
    Sub,
    Mul,
}

impl BinaryKind {
    #[inline]
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            BinaryKind::Add => a + b,
            BinaryKind::Sub => a - b,
            BinaryKind::Mul => a * b,
        }
    }

    fn name(self) -> &'static str {
        match self {
            BinaryKind::Add => "add",
            BinaryKind::Sub => "sub",
            BinaryKind::Mul => "mul",
        }
    }
}

/// Index mapping for a broadcast binary op. Each operand gets per-output-dimension strides,
/// with stride 0 on broadcast dimensions, so one odometer walk visits every
/// `(out, a, b)` offset triple without materialising the broadcast.
#[derive(Clone)]
struct Broadcast {
    out_shape: Vec<usize>,
    a_strides: Vec<usize>,
    b_strides: Vec<usize>,
}

impl Broadcast {
    fn new(a: &[usize], b: &[usize]) -> Self {
        let nd = a.len().max(b.len());
        let dim = |s: &[usize], d: usize| -> usize {
            let off = nd - s.len();
            if d < off {
                1
            } else {
                s[d - off]
            }
        };
        let out_shape: Vec<usize> = (0..nd)
            .map(|d| {
                let (x, y) = (dim(a, d), dim(b, d));
                match (x, y) {
                    _ if x == y => x,
                    (1, _) => y,
                    (_, 1) => x,
                    _ => panic!("shapes {a:?} and {b:?} are not broadcast-compatible"),
                }
            })
            .collect();
        let strides_for = |s: &[usize]| -> Vec<usize> {
            let own = kernels::contiguous_strides(s);
            let off = nd - s.len();
            (0..nd).map(|d| if d < off || (s[d - off] == 1 && out_shape[d] != 1) { 0 } else { own[d - off] }).collect()
        };
        Self { a_strides: strides_for(a), b_strides: strides_for(b), out_shape }
    }

    fn numel(&self) -> usize {
        self.out_shape.iter().product()
    }

    /// Calls `f(out_offset, a_offset, b_offset)` for every output element in row-major order.
    fn for_each(&self, mut f: impl FnMut(usize, usize, usize)) {
        let nd = self.out_shape.len();
        if self.numel() == 0 {
            return;
        }
        if nd == 0 {
            f(0, 0, 0);
            return;
        }
        let last = nd - 1;
        let (inner, sa_l, sb_l) = (self.out_shape[last], self.a_strides[last], self.b_strides[last]);
        let mut idx = vec![0usize; nd];
        let (mut oa, mut ob, mut o) = (0usize, 0usize, 0usize);
        loop {
            for i in 0..inner {
                f(o + i, oa + i * sa_l, ob + i * sb_l);
            }
            o += inner;
            // Advance the odometer over the outer dimensions.
            let mut d = last;
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                idx[d] += 1;
                oa += self.a_strides[d];
                ob += self.b_strides[d];
                if idx[d] < self.out_shape[d] {
                    break;
                }
                oa -= self.a_strides[d] * self.out_shape[d];
                ob -= self.b_strides[d] * self.out_shape[d];
                idx[d] = 0;
            }
        }
    }
}

/// Copies `src` (contiguous, shape `shape`) into a contiguous buffer with dims `d0` and
/// `d1` swapped. The output is walked in order while `src` is read through permuted strides.
fn permute_swap(src: &[f32], shape: &[usize], d0: usize, d1: usize) -> Vec<f32> {
    let src_strides = kernels::contiguous_strides(shape);
    let mut out_shape = shape.to_vec();
    out_shape.swap(d0, d1);
    let mut read_strides = src_strides;
    read_strides.swap(d0, d1);
    let walker = Broadcast { a_strides: read_strides, b_strides: vec![0; out_shape.len()], out_shape };
    let mut out = vec![0.0; src.len()];
    walker.for_each(|o, ia, _| out[o] = src[ia]);
    out
}

// ---------------------------------------------------------------------------------------------
// Finite-difference gradient checking
// ---------------------------------------------------------------------------------------------

/// Numerical gradient verification, usable by any crate that defines differentiable ops.
pub mod gradcheck {
    use super::{no_grad, Tensor};

    /// Deterministic pseudo-random weights in `[-1, 1)` (SplitMix64), independent of `rand`.
    pub fn pseudo_random(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..n)
            .map(|_| {
                state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// `L = Σ_i y_i · w_i` as a differentiable scalar.
    fn weighted_sum(y: &Tensor, w: &[f32]) -> Tensor {
        let total: f32 = y.data().iter().zip(w).map(|(a, b)| a * b).sum();
        let w = w.to_vec();
        Tensor::from_op(vec![total], &[], vec![y.clone()], "weighted_sum", move |g, _| {
            vec![Some(w.iter().map(|wi| wi * g[0]).collect())]
        })
    }

    /// Compares autograd gradients of `L = Σ f(inputs) ⊙ w` (random fixed `w`) against
    /// central differences with step `eps`, for every element of every input that
    /// requires grad. Returns the worst violation as an error message.
    pub fn check_gradients(
        inputs: &[Tensor],
        f: impl Fn(&[Tensor]) -> Tensor,
        eps: f32,
        tol: f32,
    ) -> Result<(), String> {
        for x in inputs {
            x.zero_grad();
        }
        let y = f(inputs);
        let w = pseudo_random(y.numel(), 1234);
        weighted_sum(&y, &w).backward();

        let eval = || -> f64 {
            let _g = no_grad();
            let y = f(inputs);
            let d = y.data();
            d.iter().zip(&w).map(|(a, b)| *a as f64 * *b as f64).sum()
        };

        for (xi, x) in inputs.iter().enumerate() {
            if !x.is_requires_grad() {
                continue;
            }
            let analytic = x.grad().unwrap_or_else(|| vec![0.0; x.numel()]);
            for (i, &a) in analytic.iter().enumerate() {
                let orig = x.data()[i];
                x.data_mut()[i] = orig + eps;
                let plus = eval();
                x.data_mut()[i] = orig - eps;
                let minus = eval();
                x.data_mut()[i] = orig;
                let numeric = ((plus - minus) / (2.0 * eps as f64)) as f32;
                if (a - numeric).abs() > tol * (1.0 + numeric.abs()) {
                    return Err(format!("input {xi} element {i}: analytic {a} vs numeric {numeric}"));
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-4;
    const TOL: f32 = 2e-2;

    fn param(shape: &[usize], seed: u64) -> Tensor {
        Tensor::new(gradcheck::pseudo_random(shape.iter().product(), seed), shape).requires_grad(true)
    }

    fn assert_grads(inputs: &[Tensor], f: impl Fn(&[Tensor]) -> Tensor) {
        if let Err(e) = gradcheck::check_gradients(inputs, f, EPS, TOL) {
            panic!("gradient check failed: {e}");
        }
    }

    #[test]
    fn scale_sum_mean_gradients() {
        let x = param(&[3, 4], 1);
        assert_grads(std::slice::from_ref(&x), |t| t[0].scale(-2.5));
        let s = x.sum();
        assert_eq!(s.shape(), Vec::<usize>::new());
        x.zero_grad();
        s.backward();
        assert_eq!(x.grad().unwrap(), vec![1.0; 12]);
        x.zero_grad();
        x.mean().backward();
        assert!(x.grad().unwrap().iter().all(|&g| (g - 1.0 / 12.0).abs() < 1e-7));
    }

    #[test]
    fn gradients_accumulate_across_backward_calls_until_zeroed() {
        let x = param(&[2], 2);
        x.sum().backward();
        x.scale(3.0).sum().backward();
        assert_eq!(x.grad().unwrap(), vec![4.0, 4.0]);
        x.zero_grad();
        assert!(x.grad().is_none());
    }

    #[test]
    fn shared_subexpression_receives_sum_of_paths() {
        // y = a + b where a = 2x, b = 3x via one shared intermediate z = x.scale(1).
        let x = param(&[3], 3);
        let z = x.scale(1.0);
        let y = Tensor::from_op(
            z.data().iter().map(|v| 5.0 * v).collect(),
            &[3],
            vec![z.scale(2.0), z.scale(3.0)],
            "add2",
            |g, _| vec![Some(g.to_vec()), Some(g.to_vec())],
        );
        y.sum().backward();
        assert_eq!(x.grad().unwrap(), vec![5.0; 3]);
        assert!(z.grad().is_none(), "intermediate grads are released after propagation");
    }

    #[test]
    fn no_grad_records_no_graph() {
        let x = param(&[4], 4);
        let y = {
            let _g = no_grad();
            x.scale(2.0).sum()
        };
        assert!(y.is_leaf() && !y.is_requires_grad());
        let y2 = x.scale(2.0);
        assert_eq!(y2.op_name(), Some("scale"));
    }

    #[test]
    #[should_panic(expected = "does not require grad")]
    fn backward_requires_grad_root() {
        Tensor::ones(&[2]).sum().backward();
    }

    #[test]
    fn deep_chain_does_not_overflow_stack() {
        let x = param(&[1], 5);
        let mut y = x.clone();
        for _ in 0..20_000 {
            y = y.scale(1.0);
        }
        y.sum().backward();
        assert_eq!(x.grad().unwrap(), vec![1.0]);
    }

    #[test]
    fn broadcast_forward_values() {
        let a = Tensor::from_fn(&[2, 3], |i| i as f32); // [[0,1,2],[3,4,5]]
        let row = Tensor::new(vec![10.0, 20.0, 30.0], &[3]);
        let col = Tensor::new(vec![100.0, 200.0], &[2, 1]);
        assert_eq!(a.add(&row).to_vec(), vec![10., 21., 32., 13., 24., 35.]);
        assert_eq!(a.sub(&col).to_vec(), vec![-100., -99., -98., -197., -196., -195.]);
        let outer = col.mul(&row); // [2,1] * [3] -> [2,3]
        assert_eq!(outer.shape(), vec![2, 3]);
        assert_eq!(outer.to_vec(), vec![1000., 2000., 3000., 2000., 4000., 6000.]);
        assert_eq!(a.mul(&Tensor::scalar(2.0)).to_vec(), vec![0., 2., 4., 6., 8., 10.]);
    }

    #[test]
    #[should_panic(expected = "not broadcast-compatible")]
    fn broadcast_rejects_incompatible_shapes() {
        let _ = Tensor::zeros(&[2, 3]).add(&Tensor::zeros(&[2]));
    }

    #[test]
    fn broadcast_add_mul_sub_gradients() {
        let x = param(&[2, 3, 4], 10);
        let bias = param(&[4], 11);
        assert_grads(&[x.clone(), bias.clone()], |t| t[0].add(&t[1]));
        assert_grads(&[x.clone(), bias.clone()], |t| t[0].mul(&t[1]));
        assert_grads(&[x.clone(), bias.clone()], |t| t[1].sub(&t[0]));

        let p = param(&[2, 1, 4], 12);
        let q = param(&[3, 1], 13);
        assert_grads(&[p.clone(), q.clone()], |t| t[0].mul(&t[1]));
        assert_grads(&[p.clone(), q.clone()], |t| t[0].add(&t[1]));

        let s = param(&[], 14);
        assert_grads(&[x.clone(), s], |t| t[0].mul(&t[1]));
        let same = param(&[2, 3, 4], 15);
        assert_grads(&[x, same], |t| t[0].mul(&t[1]).sub(&t[1]));
    }

    #[test]
    fn residual_branch_gradients_accumulate() {
        // y = x + x ⊙ x  =>  dy/dx = 1 + 2x
        let x = param(&[5], 16);
        let y = x.add(&x.mul(&x));
        y.sum().backward();
        let g = x.grad().unwrap();
        for (gi, xi) in g.iter().zip(x.to_vec()) {
            assert!((gi - (1.0 + 2.0 * xi)).abs() < 1e-6);
        }
        assert_grads(&[x], |t| t[0].add(&t[0].mul(&t[0])));
    }

    #[test]
    fn constant_operand_gets_no_gradient() {
        let x = param(&[3], 17);
        let c = Tensor::new(vec![1.0, 2.0, 3.0], &[3]);
        x.mul(&c).sum().backward();
        assert_eq!(x.grad().unwrap(), vec![1.0, 2.0, 3.0]);
        assert!(c.grad().is_none());
    }

    #[test]
    fn matmul_forward_matches_naive() {
        let a = param(&[3, 5], 20);
        let b = param(&[5, 4], 21);
        let c = a.matmul(&b);
        assert_eq!(c.shape(), vec![3, 4]);
        let expect = naive_matmul(3, 5, 4, &a.to_vec(), &b.to_vec());
        for (x, y) in c.to_vec().iter().zip(&expect) {
            assert!((x - y).abs() < 1e-5);
        }
        // Batched: each batch element is an independent product.
        let ab = param(&[2, 3, 5], 22);
        let bb = param(&[2, 5, 4], 23);
        let cb = ab.matmul(&bb).to_vec();
        for i in 0..2 {
            let e = naive_matmul(3, 5, 4, &ab.to_vec()[i * 15..], &bb.to_vec()[i * 20..]);
            for (x, y) in cb[i * 12..(i + 1) * 12].iter().zip(&e) {
                assert!((x - y).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn matmul_gradients_2d_shared_and_batched() {
        let a = param(&[3, 5], 24);
        let b = param(&[5, 4], 25);
        assert_grads(&[a, b.clone()], |t| t[0].matmul(&t[1]));

        let x = param(&[2, 3, 5], 26); // [B, T, D] @ [D, N]
        assert_grads(&[x, b], |t| t[0].matmul(&t[1]));

        let q = param(&[2, 2, 3, 4], 27); // [B, H, T, d] @ [B, H, d, T]
        let k = param(&[2, 2, 4, 3], 28);
        assert_grads(&[q, k], |t| t[0].matmul(&t[1]));
    }

    #[test]
    #[should_panic(expected = "inner dimensions differ")]
    fn matmul_rejects_mismatched_inner_dim() {
        let _ = Tensor::zeros(&[2, 3]).matmul(&Tensor::zeros(&[4, 2]));
    }

    #[test]
    fn activation_forward_values() {
        let x = Tensor::new(vec![-2.0, 0.0, 3.0], &[3]);
        let s = x.silu().to_vec();
        assert!((s[0] - (-2.0 / (1.0 + 2f32.exp()))).abs() < 1e-6);
        assert_eq!(s[1], 0.0);
        let p = Tensor::new(vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0], &[2, 3]).softmax().to_vec();
        assert!((p[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!((p[3] - 1.0 / 3.0).abs() < 1e-6);
        let ls = Tensor::new(vec![1.0, 2.0, 3.0], &[1, 3]).log_softmax().to_vec();
        let probs: Vec<f32> = Tensor::new(vec![1.0, 2.0, 3.0], &[1, 3]).softmax().to_vec();
        for (l, p) in ls.iter().zip(&probs) {
            assert!((l - p.ln()).abs() < 1e-6);
        }
    }

    #[test]
    fn softmax_handles_masked_minus_infinity() {
        let x = Tensor::new(vec![0.5, f32::NEG_INFINITY, 1.5], &[1, 3]);
        let p = x.softmax().to_vec();
        assert_eq!(p[1], 0.0);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn activation_gradients() {
        let x = param(&[3, 7], 30).scale(3.0).detach().requires_grad(true);
        assert_grads(std::slice::from_ref(&x), |t| t[0].silu());
        assert_grads(std::slice::from_ref(&x), |t| t[0].softmax());
        assert_grads(std::slice::from_ref(&x), |t| t[0].log_softmax());
        // Composition: softmax feeding a matmul, as in attention.
        let v = param(&[7, 2], 31);
        assert_grads(&[x, v], |t| t[0].softmax().matmul(&t[1]));
    }

    #[test]
    fn large_softmax_uses_parallel_path_correctly() {
        let rows = 512;
        let cols = 128;
        assert!(rows * cols >= PARALLEL_ROWS_THRESHOLD);
        let x = Tensor::from_fn(&[rows, cols], |i| ((i * 7919) % 101) as f32 * 0.1);
        let p = x.softmax().to_vec();
        for r in 0..rows {
            let s: f32 = p[r * cols..(r + 1) * cols].iter().sum();
            assert!((s - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn transpose_reshape_repeat_forward() {
        let x = Tensor::from_fn(&[2, 3], |i| i as f32);
        let t = x.transpose(0, 1);
        assert_eq!(t.shape(), vec![3, 2]);
        assert_eq!(t.to_vec(), vec![0., 3., 1., 4., 2., 5.]);
        assert_eq!(t.strides(), vec![2, 1]);

        let y = Tensor::from_fn(&[2, 3, 4], |i| i as f32);
        let yt = y.transpose(0, 2); // [4, 3, 2]
        let (yd, ytd) = (y.to_vec(), yt.to_vec());
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(ytd[k * 6 + j * 2 + i], yd[i * 12 + j * 4 + k]);
                }
            }
        }
        assert_eq!(x.reshape(&[3, 2]).shape(), vec![3, 2]);

        let r = Tensor::from_fn(&[1, 2, 2], |i| i as f32).repeat_interleave(1, 3);
        assert_eq!(r.shape(), vec![1, 6, 2]);
        assert_eq!(r.to_vec(), vec![0., 1., 0., 1., 0., 1., 2., 3., 2., 3., 2., 3.]);
    }

    #[test]
    fn shape_op_gradients() {
        let x = param(&[2, 3, 4], 40);
        assert_grads(std::slice::from_ref(&x), |t| t[0].transpose(1, 2));
        assert_grads(std::slice::from_ref(&x), |t| t[0].transpose(0, 2));
        assert_grads(std::slice::from_ref(&x), |t| t[0].reshape(&[6, 4]).transpose(0, 1));
        assert_grads(std::slice::from_ref(&x), |t| t[0].repeat_interleave(1, 2));
        assert_grads(&[x], |t| t[0].repeat_interleave(2, 3).mul(&t[0].repeat_interleave(2, 3)));
    }

    #[test]
    fn reshape_and_detach_share_storage_copy_on_write() {
        let x = Tensor::new((0..12).map(|i| i as f32).collect(), &[3, 4]).requires_grad(true);
        let y = x.reshape(&[2, 6]);
        assert!(y.shares_storage_with(&x), "reshape must not copy");
        assert_eq!(y.shape(), vec![2, 6]);
        let d = x.detach();
        assert!(d.shares_storage_with(&x));
        // Writing through any handle copies first, so the others keep their values.
        d.copy_from_slice(&[0.0; 12]);
        assert!(!d.shares_storage_with(&x));
        assert_eq!(x.to_vec()[11], 11.0);
        assert_eq!(y.to_vec()[11], 11.0);
        x.with_data_and_grad_mut(|data, _| data[0] = 100.0);
        assert_eq!((x.to_vec()[0], y.to_vec()[0]), (100.0, 0.0), "y keeps the values it was made from");
        y.data_mut()[1] = -1.0;
        assert_eq!(x.to_vec()[1], 1.0);
        // Gradients still flow through the shared reshape.
        y.scale(2.0).sum().backward();
        assert_eq!(x.grad().unwrap(), vec![2.0; 12]);
    }

    #[test]
    #[should_panic(expected = "changes element count")]
    fn reshape_rejects_wrong_numel() {
        let _ = Tensor::zeros(&[2, 3]).reshape(&[4]);
    }

    #[test]
    fn embedding_lookup_gathers_and_scatter_adds() {
        let w = Tensor::from_fn(&[4, 2], |i| i as f32).requires_grad(true);
        let e = Tensor::embedding_lookup(&w, &[2, 0, 2]);
        assert_eq!(e.shape(), vec![3, 2]);
        assert_eq!(e.to_vec(), vec![4., 5., 0., 1., 4., 5.]);
        e.sum().backward();
        // Row 2 used twice, row 0 once, rows 1 and 3 untouched.
        assert_eq!(w.grad().unwrap(), vec![1., 1., 0., 0., 2., 2., 0., 0.]);

        let w2 = param(&[5, 3], 50);
        assert_grads(&[w2], |t| Tensor::embedding_lookup(&t[0], &[4, 1, 1, 0]));
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn embedding_lookup_rejects_bad_ids() {
        let _ = Tensor::embedding_lookup(&Tensor::zeros(&[3, 2]), &[3]);
    }

    fn naive_matmul(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                c[i * n + j] = (0..k).map(|p| a[i * k + p] * b[p * n + j]).sum();
            }
        }
        c
    }

    fn transpose2d(rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let mut t = vec![0.0; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = x[r * cols + c];
            }
        }
        t
    }

    #[test]
    fn construction_shape_and_strides() {
        let t = Tensor::from_fn(&[2, 3, 4], |i| i as f32);
        assert_eq!(t.shape(), vec![2, 3, 4]);
        assert_eq!(t.strides(), vec![12, 4, 1]);
        assert_eq!(t.numel(), 24);
        assert_eq!(t.data()[23], 23.0);
        assert_eq!(Tensor::scalar(3.5).item(), 3.5);
        assert!(Tensor::scalar(1.0).shape().is_empty());
        assert!(Tensor::zeros(&[3]).is_leaf());
    }

    #[test]
    #[should_panic(expected = "does not match shape")]
    fn construction_rejects_bad_length() {
        let _ = Tensor::new(vec![1.0; 5], &[2, 3]);
    }

    /// The devices a test should cover: the CPU, plus the GPU when one is usable.
    fn test_devices(what: &str) -> Vec<device::Device> {
        let mut devices = vec![device::Device::Cpu];
        if device::gpu_for_test(what) {
            devices.push(device::Device::Gpu);
        }
        devices
    }

    #[test]
    fn gemm_matches_naive_for_all_transpose_combinations() {
        for dev in test_devices("gemm_matches_naive_for_all_transpose_combinations") {
            device::with_device(dev, || {
                for m in [5, 1, 70] {
                    check_gemm_shape(m, 7, 3);
                }
            });
        }
    }

    /// A few rows times a large matrix takes its own path on the CPU.
    #[test]
    fn few_rows_times_a_large_matrix_matches_naive() {
        let (k, n) = (261, 303);
        let x = |len, seed| gradcheck::pseudo_random(len, seed);
        let b = x(k * n, 71);
        for m in [2, 4, 8, 9] {
            let a = x(m * k, 70);
            let want = naive_matmul(m, k, n, &a, &b);
            let mut c = vec![f32::NAN; m * n];
            kernels::gemm_cpu(m, k, n, &a, false, &b, false, &mut c, false);
            assert!(c.iter().zip(&want).all(|(c, w)| (c - w).abs() < 1e-3), "m = {m}");
            kernels::gemm_cpu(m, k, n, &a, false, &b, false, &mut c, true);
            assert!(c.iter().zip(&want).all(|(c, w)| (c - 2.0 * w).abs() < 2e-3), "m = {m}, accumulating");
        }
    }

    #[test]
    fn batched_gemm_matches_per_batch_gemm_on_both_devices() {
        let (batch, m, k, n) = (4, 9, 6, 11);
        let a = gradcheck::pseudo_random(batch * m * k, 60);
        let b = gradcheck::pseudo_random(batch * n * k, 61);
        let mut want = vec![0.0; batch * m * n];
        for i in 0..batch {
            kernels::gemm_cpu(m, k, n, &a[i * m * k..], false, &b[i * n * k..], true, &mut want[i * m * n..], false);
        }
        for dev in test_devices("batched_gemm_matches_per_batch_gemm_on_both_devices") {
            let mut got = vec![0.0; batch * m * n];
            device::with_device(dev, || kernels::batched_gemm(batch, m, k, n, &a, false, &b, true, &mut got, false));
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() < 1e-4, "{dev:?}: {g} vs {w}");
            }
        }
    }

    #[test]
    fn matmul_gradients_on_cpu_and_gpu() {
        for dev in test_devices("matmul_gradients_on_cpu_and_gpu") {
            device::with_device(dev, || {
                let a = param(&[2, 3, 5], 62);
                let b = param(&[5, 4], 63);
                assert_grads(&[a.clone(), b], |t| t[0].matmul(&t[1]));
                let k = param(&[2, 5, 3], 64);
                assert_grads(&[a, k], |t| t[0].matmul(&t[1]));
            });
        }
    }

    #[test]
    fn device_override_is_scoped() {
        let before = device::current();
        device::with_device(device::Device::Cpu, || {
            assert_eq!(device::current(), device::Device::Cpu);
            device::with_device(device::Device::Gpu, || {
                let expect = if device::gpu().is_some() { device::Device::Gpu } else { device::Device::Cpu };
                assert_eq!(device::current(), expect);
            });
            assert_eq!(device::current(), device::Device::Cpu);
        });
        assert_eq!(device::current(), before);
        assert!("GPU".parse::<device::DevicePreference>().is_ok());
        assert!("tpu".parse::<device::DevicePreference>().is_err());
        eprintln!("default device: {}", device::describe());
    }

    fn check_gemm_shape(m: usize, k: usize, n: usize) {
        let a: Vec<f32> = (0..m * k).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..k * n).map(|i| (i as f32 * 0.71).cos()).collect();
        let expect = naive_matmul(m, k, n, &a, &b);
        let at = transpose2d(m, k, &a);
        let bt = transpose2d(k, n, &b);
        for (aa, ta) in [(&a, false), (&at, true)] {
            for (bb, tb) in [(&b, false), (&bt, true)] {
                let mut c = vec![f32::NAN; m * n];
                kernels::gemm(m, k, n, aa, ta, bb, tb, &mut c, false);
                for (x, y) in c.iter().zip(&expect) {
                    assert!((x - y).abs() < 1e-5, "trans=({ta},{tb}): {x} vs {y}");
                }
            }
        }
        // Accumulate mode adds onto C.
        let mut c = expect.clone();
        kernels::gemm(m, k, n, &a, false, &b, false, &mut c, true);
        for (x, y) in c.iter().zip(&expect) {
            assert!((x - 2.0 * y).abs() < 1e-5);
        }
    }

    #[test]
    fn softmax_kernel_is_stable() {
        let mut row = vec![1000.0, 1001.0, 1002.0];
        kernels::softmax_inplace(&mut row);
        let sum: f32 = row.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(row[2] > row[1] && row[1] > row[0]);
        // One likely token and many that together add 1e-3, each below what f32 can add to 1.
        let mut row = vec![(1e-8f32).ln(); 100_001];
        row[0] = 0.0;
        assert!((kernels::log_sum_exp(&row) - 1.001f32.ln()).abs() < 1e-6);
        let lse = kernels::log_sum_exp(&[1000.0, 1000.0]);
        assert!((lse - (1000.0 + 2f32.ln())).abs() < 1e-3);
    }

    #[test]
    fn no_grad_guard_nests_and_restores() {
        assert!(is_grad_enabled());
        {
            let _outer = no_grad();
            assert!(!is_grad_enabled());
            {
                let _inner = no_grad();
                assert!(!is_grad_enabled());
            }
            assert!(!is_grad_enabled());
        }
        assert!(is_grad_enabled());
    }

    #[test]
    fn data_and_grad_mutation() {
        let t = Tensor::zeros(&[3]).requires_grad(true);
        t.data_mut()[1] = 5.0;
        assert_eq!(t.to_vec(), vec![0.0, 5.0, 0.0]);
        t.with_data_and_grad_mut(|data, grad| {
            assert!(grad.is_none());
            data[0] = 1.0;
        });
        assert_eq!(t.data()[0], 1.0);
        assert!(t.is_requires_grad());
        let d = t.detach();
        assert!(!d.ptr_eq(&t) && !d.is_requires_grad());
    }
}
