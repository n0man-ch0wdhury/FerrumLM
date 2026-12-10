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
    /// `C = op(A) · op(B)` (or `C += …` when `accumulate`), all row-major.
    ///
    /// `op(A)` is `[m, k]`: `a` is stored `[m, k]`, or `[k, m]` when `a_trans`.
    /// `op(B)` is `[k, n]`: `b` is stored `[k, n]`, or `[n, k]` when `b_trans`.
    /// `c` is `[m, n]`. Transposes are free: they only swap the strides handed to SGEMM.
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

    /// `log Σ exp(row)`, computed stably.
    pub fn log_sum_exp(row: &[f32]) -> f32 {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|&v| (v - max).exp()).sum();
        max + sum.ln()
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
    data: Vec<f32>,
    grad: Option<Vec<f32>>,
    shape: Vec<usize>,
    strides: Vec<usize>,
    requires_grad: bool,
    op: Option<Arc<BackwardOp>>,
}

/// Reference-counted, lock-protected n-dimensional `f32` tensor.
#[derive(Clone)]
pub struct Tensor(Arc<RwLock<TensorInner>>);

/// Read guard dereferencing to a tensor's data slice.
pub struct DataRef<'a>(RwLockReadGuard<'a, TensorInner>);

impl Deref for DataRef<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0.data
    }
}

/// Write guard dereferencing to a tensor's mutable data slice.
pub struct DataMut<'a>(RwLockWriteGuard<'a, TensorInner>);

impl Deref for DataMut<'_> {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.0.data
    }
}

impl DerefMut for DataMut<'_> {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.0.data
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
        self.read().data.clone()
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
        f(data, grad.as_deref_mut())
    }

    /// Overwrites the data with `values` (same length), keeping shape and graph state.
    pub fn copy_from_slice(&self, values: &[f32]) {
        self.write().data.copy_from_slice(values);
    }

    /// A new leaf sharing no graph history (data is copied).
    pub fn detach(&self) -> Tensor {
        let inner = self.read();
        Tensor::new(inner.data.clone(), &inner.shape)
    }

    /// `true` if both handles refer to the same tensor node.
    pub fn ptr_eq(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn gemm_matches_naive_for_all_transpose_combinations() {
        let (m, k, n) = (5, 7, 3);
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
