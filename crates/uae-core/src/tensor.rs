//! Structure-of-arrays tensor storage.
//!
//! Element data for every tensor lives in one contiguous `f32` arena. Per-tensor
//! metadata (offset, length, shape, strides) lives in separate parallel arrays,
//! so metadata scans never touch element data and element data is a single raw
//! primitive slice that can be uploaded to the GPU in one copy.
//!
//! Capacity is fixed at construction: [`TensorStore::insert`] never reallocates,
//! it returns [`CoreError::CapacityExceeded`] instead.

use crate::error::{CoreError, Result};

/// Maximum supported tensor rank.
pub const MAX_RANK: usize = 4;

/// Dense row-major shape with up to [`MAX_RANK`] dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: [u32; MAX_RANK],
    rank: u8,
}

impl Shape {
    /// Build a shape. Every dimension must be non-zero and the total element
    /// count must fit in `u32` (the GPU kernels index with `u32`).
    pub fn new(dims: &[u32]) -> Result<Self> {
        if dims.is_empty() || dims.len() > MAX_RANK {
            return Err(CoreError::InvalidShape("rank must be in 1..=MAX_RANK"));
        }
        let mut numel: u32 = 1;
        let mut out = [1u32; MAX_RANK];
        for (slot, &d) in out.iter_mut().zip(dims) {
            if d == 0 {
                return Err(CoreError::InvalidShape("zero-sized dimension"));
            }
            numel = numel
                .checked_mul(d)
                .ok_or(CoreError::InvalidShape("element count overflows u32"))?;
            *slot = d;
        }
        Ok(Self {
            dims: out,
            // dims.len() <= MAX_RANK (4) was checked above.
            rank: dims.len() as u8,
        })
    }

    /// Rank-2 shape `[rows, cols]`.
    pub fn matrix(rows: u32, cols: u32) -> Result<Self> {
        Self::new(&[rows, cols])
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.rank as usize
    }

    /// The active dimensions.
    pub fn dims(&self) -> &[u32] {
        &self.dims[..self.rank()]
    }

    /// Total element count (validated to fit in `u32` at construction).
    pub fn numel(&self) -> usize {
        self.dims().iter().map(|&d| d as usize).product()
    }

    /// Row-major contiguous strides, in elements. Unused trailing entries are 0.
    pub fn contiguous_strides(&self) -> [u32; MAX_RANK] {
        let mut strides = [0u32; MAX_RANK];
        let mut acc = 1u32;
        for i in (0..self.rank()).rev() {
            strides[i] = acc;
            // Cannot overflow: the full product was checked in `new`.
            acc *= self.dims[i];
        }
        strides
    }
}

/// Index of a tensor inside a [`TensorStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TensorId(pub u32);

/// Fixed-capacity SOA tensor store.
#[derive(Debug)]
pub struct TensorStore {
    // --- element data: one contiguous primitive arena ---
    data: Vec<f32>,
    data_capacity: usize,
    // --- metadata: parallel arrays indexed by TensorId ---
    offsets: Vec<u32>,
    lens: Vec<u32>,
    shapes: Vec<Shape>,
    strides: Vec<[u32; MAX_RANK]>,
    tensor_capacity: usize,
}

impl TensorStore {
    /// Allocate a store for at most `max_tensors` tensors holding at most
    /// `max_elements` `f32` values in total. This is the only allocation the
    /// store ever performs.
    pub fn with_capacity(max_tensors: usize, max_elements: usize) -> Result<Self> {
        if max_elements > u32::MAX as usize || max_tensors > u32::MAX as usize {
            return Err(CoreError::CapacityExceeded(
                "store capacity must fit in u32",
            ));
        }
        Ok(Self {
            data: Vec::with_capacity(max_elements),
            data_capacity: max_elements,
            offsets: Vec::with_capacity(max_tensors),
            lens: Vec::with_capacity(max_tensors),
            shapes: Vec::with_capacity(max_tensors),
            strides: Vec::with_capacity(max_tensors),
            tensor_capacity: max_tensors,
        })
    }

    fn reserve_slot(&mut self, shape: Shape) -> Result<(TensorId, usize)> {
        let n = shape.numel();
        if self.offsets.len() >= self.tensor_capacity {
            return Err(CoreError::CapacityExceeded("tensor slots"));
        }
        if self.data.len() + n > self.data_capacity {
            return Err(CoreError::CapacityExceeded("tensor element arena"));
        }
        let id = TensorId(self.offsets.len() as u32);
        let off = self.data.len();
        // Both fit in u32: capacities were bounded in `with_capacity`.
        self.offsets.push(off as u32);
        self.lens.push(n as u32);
        self.shapes.push(shape);
        self.strides.push(shape.contiguous_strides());
        Ok((id, off))
    }

    /// Copy `values` into the arena as a new tensor of `shape`.
    pub fn insert(&mut self, shape: Shape, values: &[f32]) -> Result<TensorId> {
        if values.len() != shape.numel() {
            return Err(CoreError::LengthMismatch {
                expected: shape.numel(),
                got: values.len(),
            });
        }
        let (id, _) = self.reserve_slot(shape)?;
        // Capacity was checked: this never reallocates.
        self.data.extend_from_slice(values);
        Ok(id)
    }

    /// Add a zero-filled tensor of `shape`.
    pub fn insert_zeroed(&mut self, shape: Shape) -> Result<TensorId> {
        let (id, off) = self.reserve_slot(shape)?;
        self.data.resize(off + shape.numel(), 0.0);
        Ok(id)
    }

    fn range(&self, id: TensorId) -> Result<std::ops::Range<usize>> {
        let i = id.0 as usize;
        let off = *self
            .offsets
            .get(i)
            .ok_or(CoreError::InvalidId("tensor id"))? as usize;
        Ok(off..off + self.lens[i] as usize)
    }

    /// Element data of one tensor.
    pub fn data(&self, id: TensorId) -> Result<&[f32]> {
        let r = self.range(id)?;
        Ok(&self.data[r])
    }

    /// Mutable element data of one tensor.
    pub fn data_mut(&mut self, id: TensorId) -> Result<&mut [f32]> {
        let r = self.range(id)?;
        Ok(&mut self.data[r])
    }

    /// Shape of one tensor.
    pub fn shape(&self, id: TensorId) -> Result<Shape> {
        self.shapes
            .get(id.0 as usize)
            .copied()
            .ok_or(CoreError::InvalidId("tensor id"))
    }

    /// Strides (elements) of one tensor.
    pub fn strides(&self, id: TensorId) -> Result<[u32; MAX_RANK]> {
        self.strides
            .get(id.0 as usize)
            .copied()
            .ok_or(CoreError::InvalidId("tensor id"))
    }

    /// The whole element arena as one raw contiguous slice.
    pub fn arena(&self) -> &[f32] {
        &self.data
    }

    /// Element offset of a tensor within [`Self::arena`].
    pub fn offset(&self, id: TensorId) -> Result<u32> {
        self.offsets
            .get(id.0 as usize)
            .copied()
            .ok_or(CoreError::InvalidId("tensor id"))
    }

    /// Number of live tensors.
    pub fn len(&self) -> usize {
        self.offsets.len()
    }

    /// `true` when no tensors are stored.
    pub fn is_empty(&self) -> bool {
        self.offsets.is_empty()
    }

    /// Split the arena into everything before tensor `id` (read-only) and the
    /// data of `id` itself (mutable). `id` must be the most recently inserted
    /// tensor; this lets an op read earlier tensors while writing its output.
    pub fn split_last_mut(&mut self, id: TensorId) -> Result<(&[f32], &mut [f32])> {
        if id.0 as usize + 1 != self.offsets.len() {
            return Err(CoreError::InvalidId("split_last_mut needs the last tensor"));
        }
        let r = self.range(id)?;
        let (prefix, rest) = self.data.split_at_mut(r.start);
        Ok((prefix, &mut rest[..r.len()]))
    }

    /// Drop all tensors but keep every allocation (O(1), no free).
    pub fn clear(&mut self) {
        self.data.clear();
        self.offsets.clear();
        self.lens.clear();
        self.shapes.clear();
        self.strides.clear();
    }

    /// Fixed element capacity.
    pub fn element_capacity(&self) -> usize {
        self.data_capacity
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_validation_and_strides() {
        assert!(Shape::new(&[]).is_err());
        assert!(Shape::new(&[1, 2, 3, 4, 5]).is_err());
        assert!(Shape::new(&[3, 0]).is_err());
        assert!(Shape::new(&[u32::MAX, 2]).is_err());
        let s = Shape::new(&[2, 3, 4]).unwrap();
        assert_eq!(s.numel(), 24);
        assert_eq!(s.contiguous_strides(), [12, 4, 1, 0]);
    }

    #[test]
    fn soa_store_is_contiguous_and_never_reallocates() {
        let mut st = TensorStore::with_capacity(4, 16).unwrap();
        let base = st.arena().as_ptr();
        let a = st
            .insert(Shape::matrix(2, 2).unwrap(), &[1.0, 2.0, 3.0, 4.0])
            .unwrap();
        let b = st.insert_zeroed(Shape::new(&[3]).unwrap()).unwrap();
        assert_eq!(st.data(a).unwrap(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(st.data(b).unwrap(), &[0.0; 3]);
        assert_eq!(st.offset(b).unwrap(), 4);
        assert_eq!(st.arena().len(), 7);
        // Over capacity is an error, not a reallocation.
        assert!(matches!(
            st.insert(Shape::new(&[10]).unwrap(), &[0.0; 10]),
            Err(CoreError::CapacityExceeded(_))
        ));
        st.clear();
        st.insert(Shape::new(&[16]).unwrap(), &[1.0; 16]).unwrap();
        assert_eq!(st.arena().as_ptr(), base, "arena must not move");
        assert!(st.data(TensorId(9)).is_err());
        assert!(matches!(
            st.insert(Shape::new(&[2]).unwrap(), &[1.0]),
            Err(CoreError::LengthMismatch { .. })
        ));
    }
}
