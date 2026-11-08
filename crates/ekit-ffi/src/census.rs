//! C ABI of the census generator (`ekit_core::census`, `docs/census.md`):
//! a seeded, deterministic NPC population from a `.census` spec, written
//! into caller buffers, plus its names and a check against a brain.

use std::ffi::c_char;
use std::ptr;

use ekit_core::census::{brain_style_ids, check, CensusSpec, Population};

use super::{fail, guard, map_err, EktBrain, EktStatus, EKT_NO_ID};

/// `ekt_census_generate` flag: use the `seed` argument instead of the
/// spec's own seed (one spec, a different village per seed).
pub const EKT_CENSUS_SEED_OVERRIDE: u32 = 1;

/// `ekt_census_name` kinds: parameters, by column (`0..param_count`).
pub const EKT_CENSUS_NAME_PARAM: u32 = 0;
/// `ekt_census_name` kinds: census styles (`0..style_count`; 0 is the
/// default style).
pub const EKT_CENSUS_NAME_STYLE: u32 = 1;
/// `ekt_census_name` kinds: archetypes (`0..archetype_count`; 0 is `base`).
pub const EKT_CENSUS_NAME_ARCHETYPE: u32 = 2;

/// Caller buffers `ekt_census_generate` fills. Every pointer may be NULL
/// (that output is skipped). The call checks every capacity before it
/// writes anything: all or nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktCensusBuffers {
    /// `[row_capacity]`: each NPC's id (`ids from` + row).
    pub npc_ids: *mut u32,
    /// `[row_capacity]`: each NPC's style: the brain's style id when a
    /// brain is given, else the census style index (`EKT_CENSUS_NAME_STYLE`).
    pub style_ids: *mut u32,
    /// `[row_capacity]`: each NPC's archetype index (0 = `base`).
    pub archetype_ids: *mut u32,
    /// `[row_capacity * param_stride]`: row `i`'s param `j` at
    /// `i * param_stride + j`, in census param order; floats past
    /// `param_count` in a row are left untouched.
    pub params: *mut f32,
    /// `[param_count]`: the brain feature id of each param, or `EKT_NO_ID`
    /// (no brain given, or the brain has no such feature).
    pub param_feature_ids: *mut u32,
    /// `[names_capacity]` bytes: every NPC's name, NUL-terminated, one
    /// after the other in row order (`EktCensusInfo::names_bytes` in all).
    pub names: *mut c_char,
    /// Bytes `names` holds.
    pub names_capacity: usize,
    /// Rows `npc_ids`, `style_ids`, `archetype_ids` and `params` hold.
    pub row_capacity: u32,
    /// Floats per row of `params` (`>= param_count`).
    pub param_stride: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0.
    pub reserved_tail: [u64; 4],
}

/// What `ekt_census_generate` generated (written even when a buffer is too
/// small, so one call with `buffers == NULL` sizes everything).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktCensusInfo {
    /// NPCs.
    pub population: u32,
    /// Parameters per NPC.
    pub param_count: u32,
    /// Census styles (the default style included).
    pub style_count: u32,
    /// Archetypes (`base` included).
    pub archetype_count: u32,
    /// The seed used.
    pub seed: u64,
    /// FNV-1a digest of the population (`docs/census.md`): equal digests,
    /// the same population bit for bit.
    pub digest: u64,
    /// Bytes every name takes in `EktCensusBuffers::names`, NULs included.
    pub names_bytes: u64,
    /// `style` lines that could not take their whole share (too few NPCs
    /// met their conditions).
    pub unfilled_rules: u32,
    /// NPCs those lines are short by, in all.
    pub unfilled_npcs: u32,
    /// Reserved for fields added after the ABI freeze; written as 0.
    pub reserved_tail: [u32; 8],
}

/// Parse `spec_len` bytes of UTF-8 spec text.
///
/// # Safety
/// `spec` valid for `spec_len` bytes (checked for NULL).
unsafe fn read_spec(spec: *const c_char, spec_len: usize) -> Result<CensusSpec, EktStatus> {
    if spec.is_null() {
        return Err(fail(EktStatus::NullPointer, "spec is NULL"));
    }
    if spec_len > isize::MAX as usize {
        return Err(fail(EktStatus::InvalidArgument, "spec_len too large"));
    }
    // SAFETY: valid for `spec_len` bytes by contract.
    let bytes = unsafe { std::slice::from_raw_parts(spec.cast::<u8>(), spec_len) };
    let text = std::str::from_utf8(bytes)
        .map_err(|_| fail(EktStatus::InvalidArgument, "census spec is not UTF-8"))?;
    CensusSpec::from_text(text).map_err(map_err)
}

/// Copy `text` into `buf` (NUL-terminated, truncated to `buf_len - 1`
/// bytes) and its full length into `*out_len`.
///
/// # Safety
/// `buf` valid for `buf_len` writes (NULL allowed when `buf_len == 0`);
/// `out_len` NULL or valid for a write.
pub(crate) unsafe fn write_text(
    text: &str,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> Result<(), EktStatus> {
    let bytes = text.as_bytes();
    if !out_len.is_null() {
        // SAFETY: non-null and writable by contract.
        unsafe { out_len.write(bytes.len()) };
    }
    if buf_len > 0 {
        if buf.is_null() {
            return Err(fail(EktStatus::NullPointer, "buf is NULL"));
        }
        let n = bytes.len().min(buf_len - 1);
        // SAFETY: `buf` is non-null and valid for `buf_len` writes.
        unsafe {
            ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
            buf.add(n).write(0);
        }
    }
    Ok(())
}

fn aligned<T>(p: *mut T, what: &str) -> Result<(), EktStatus> {
    if p.is_null() || p.is_aligned() {
        Ok(())
    } else {
        Err(fail(
            EktStatus::InvalidArgument,
            &format!("{what} is misaligned"),
        ))
    }
}

/// Generate the population of a `.census` spec (`spec_len` bytes of UTF-8
/// text; see docs/census.md): the same spec and seed give the same
/// population, bit for bit, on every platform. `flags` is 0 or
/// `EKT_CENSUS_SEED_OVERRIDE` (use `seed` instead of the spec's seed).
///
/// `brain` may be NULL. With a brain, `style_ids` are the brain's style ids
/// (the spec's unnamed default style is the brain's style 0) and a census
/// style the brain lacks is `EKT_STATUS_INVALID_ARGUMENT`; `param_feature_ids`
/// name each param's feature column in the brain's rows.
///
/// `*out_info` (may be NULL) is written first, so a call with `buffers ==
/// NULL` sizes the buffers. A buffer smaller than it needs is
/// `EKT_STATUS_CAPACITY_EXCEEDED` (`param_stride < param_count`:
/// `EKT_STATUS_SHAPE_MISMATCH`) and nothing is written to any buffer. A spec
/// error names its line (`census line 7: ...`). Allocates while it runs.
///
/// # Safety
/// `spec` valid for `spec_len` bytes; `brain` NULL or a live handle;
/// `buffers` NULL or valid for a read, its non-NULL pointers valid for the
/// writes its capacities describe; `out_info` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_census_generate(
    spec: *const c_char,
    spec_len: usize,
    seed: u64,
    flags: u32,
    brain: *const EktBrain,
    buffers: *const EktCensusBuffers,
    out_info: *mut EktCensusInfo,
) -> EktStatus {
    guard(|| {
        if flags & !EKT_CENSUS_SEED_OVERRIDE != 0 {
            return Err(fail(EktStatus::InvalidArgument, "unknown flags"));
        }
        // SAFETY: caller contract.
        let spec = unsafe { read_spec(spec, spec_len) }?;
        // SAFETY: NULL allowed; liveness is caller contract.
        let brain = unsafe { brain.as_ref() }.map(|b| &b.inner);
        // SAFETY: NULL allowed; readable by contract.
        let buffers = unsafe { buffers.as_ref() };
        if buffers.is_some_and(|b| b.reserved_tail != [0; 4]) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "EktCensusBuffers.reserved_tail must be 0",
            ));
        }
        let pop = spec.generate_with_seed(if flags & EKT_CENSUS_SEED_OVERRIDE != 0 {
            seed
        } else {
            spec.seed()
        });
        let names_bytes: usize = pop.names().iter().map(|n| n.len() + 1).sum();
        let info = EktCensusInfo {
            population: pop.len() as u32,
            param_count: pop.param_count() as u32,
            style_count: spec.style_names().len() as u32,
            archetype_count: spec.archetypes().len() as u32,
            seed: pop.seed(),
            digest: pop.digest(),
            names_bytes: names_bytes as u64,
            unfilled_rules: pop.unfilled().len() as u32,
            unfilled_npcs: pop.unfilled().iter().map(|u| u.wanted - u.got).sum(),
            reserved_tail: [0; 8],
        };
        if !out_info.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_info.write(info) };
        }
        let styles = match brain {
            Some(b) => Some(brain_style_ids(&spec, b).map_err(|s| {
                fail(
                    EktStatus::InvalidArgument,
                    &format!("census style '{s}' is not a style of the brain"),
                )
            })?),
            None => None,
        };
        let Some(b) = buffers else {
            return Ok(());
        };
        // SAFETY: caller contract.
        unsafe { write_population(&spec, &pop, brain, styles.as_deref(), b, names_bytes) }
    })
}

/// Check every capacity of `b`, then fill it.
///
/// # Safety
/// `b`'s non-NULL pointers valid for the writes its capacities describe.
unsafe fn write_population(
    spec: &CensusSpec,
    pop: &Population,
    brain: Option<&ekit_core::Brain>,
    styles: Option<&[u32]>,
    b: &EktCensusBuffers,
    names_bytes: usize,
) -> Result<(), EktStatus> {
    let (n, p) = (pop.len(), pop.param_count());
    aligned(b.npc_ids, "npc_ids")?;
    aligned(b.style_ids, "style_ids")?;
    aligned(b.archetype_ids, "archetype_ids")?;
    aligned(b.params, "params")?;
    aligned(b.param_feature_ids, "param_feature_ids")?;
    let rows = [
        b.npc_ids.is_null(),
        b.style_ids.is_null(),
        b.archetype_ids.is_null(),
        b.params.is_null(),
    ];
    if rows.iter().any(|null| !null) && (b.row_capacity as usize) < n {
        return Err(fail(
            EktStatus::CapacityExceeded,
            &format!("row_capacity {} < population {n}", b.row_capacity),
        ));
    }
    if (!b.params.is_null() || !b.param_feature_ids.is_null()) && (b.param_stride as usize) < p {
        return Err(fail(
            EktStatus::ShapeMismatch,
            &format!("param_stride {} < param_count {p}", b.param_stride),
        ));
    }
    if !b.names.is_null() && b.names_capacity < names_bytes {
        return Err(fail(
            EktStatus::CapacityExceeded,
            &format!(
                "names_capacity {} < names_bytes {names_bytes}",
                b.names_capacity
            ),
        ));
    }
    let stride = b.param_stride as usize;
    if !b.params.is_null() && n.checked_mul(stride).is_none() {
        return Err(fail(EktStatus::InvalidArgument, "params size overflows"));
    }
    // SAFETY (every write below): non-null, aligned, and valid for the
    // capacity checked above by contract.
    for i in 0..n {
        unsafe {
            if !b.npc_ids.is_null() {
                b.npc_ids.add(i).write(pop.ids()[i]);
            }
            if !b.style_ids.is_null() {
                let s = pop.styles()[i];
                b.style_ids
                    .add(i)
                    .write(styles.map_or(s, |m| m[s as usize]));
            }
            if !b.archetype_ids.is_null() {
                b.archetype_ids.add(i).write(pop.archetypes()[i]);
            }
            if !b.params.is_null() {
                ptr::copy_nonoverlapping(pop.row(i).as_ptr(), b.params.add(i * stride), p);
            }
        }
    }
    if !b.param_feature_ids.is_null() {
        for (j, name) in spec.param_names().iter().enumerate() {
            let id = brain
                .and_then(|br| br.feature_id(name))
                .unwrap_or(EKT_NO_ID);
            // SAFETY: as above.
            unsafe { b.param_feature_ids.add(j).write(id) };
        }
    }
    if !b.names.is_null() {
        let mut at = 0;
        for name in pop.names() {
            // SAFETY: as above; `at + len + 1 <= names_bytes <= names_capacity`.
            unsafe {
                ptr::copy_nonoverlapping(
                    name.as_ptr().cast::<c_char>(),
                    b.names.add(at),
                    name.len(),
                );
                b.names.add(at + name.len()).write(0);
            }
            at += name.len() + 1;
        }
    }
    Ok(())
}

/// Copy the NUL-terminated name at `index` of one `EKT_CENSUS_NAME_*` kind
/// of a `.census` spec into `buf` (up to `buf_len` bytes, always
/// NUL-terminated when `buf_len > 0`; `*out_len`, if non-NULL, is the full
/// length excluding NUL). The counts are in `EktCensusInfo`. An unknown kind
/// or an index past the count is `EKT_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `spec` valid for `spec_len` bytes; `buf` valid for `buf_len` writes (NULL
/// allowed when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_census_name(
    spec: *const c_char,
    spec_len: usize,
    kind: u32,
    index: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: caller contract.
        let spec = unsafe { read_spec(spec, spec_len) }?;
        let i = index as usize;
        let name = match kind {
            EKT_CENSUS_NAME_PARAM => spec.param_names().get(i),
            EKT_CENSUS_NAME_STYLE => spec.style_names().get(i),
            EKT_CENSUS_NAME_ARCHETYPE => spec.archetypes().get(i).map(|a| &a.name),
            _ => return Err(fail(EktStatus::InvalidArgument, "unknown census name kind")),
        }
        .ok_or_else(|| fail(EktStatus::InvalidArgument, "index out of range"))?;
        // SAFETY: caller contract.
        unsafe { write_text(name, buf, buf_len, out_len) }
    })
}

/// Check a `.census` spec against the brain that will play it: params the
/// brain never reads (`unread-param`), `times` params the census does not
/// set (`unset-param`), census styles the brain lacks (`unknown-style`) and
/// brain styles the census never assigns (`unused-style`). Writes one
/// `code: message` line per finding, each ending in `\n`, into `buf` (up to
/// `buf_len` bytes, always NUL-terminated when `buf_len > 0`). `*out_len`
/// (may be NULL) is the full text length in bytes (excluding NUL);
/// `*out_count` (may be NULL) the number of findings, 0 when they match.
/// Call with `buf_len == 0` to size the buffer.
///
/// # Safety
/// `spec` valid for `spec_len` bytes; `brain` a live handle; `buf` valid for
/// `buf_len` writes (NULL allowed when `buf_len == 0`); `out_len` and
/// `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_census_check(
    spec: *const c_char,
    spec_len: usize,
    brain: *const EktBrain,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: caller contract.
        let spec = unsafe { read_spec(spec, spec_len) }?;
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let found = check(&spec, &b.inner);
        let mut text = String::new();
        for w in &found {
            text.push_str(w.code);
            text.push_str(": ");
            text.push_str(&w.message);
            text.push('\n');
        }
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(found.len() as u32) };
        }
        // SAFETY: caller contract.
        unsafe { write_text(&text, buf, buf_len, out_len) }
    })
}
