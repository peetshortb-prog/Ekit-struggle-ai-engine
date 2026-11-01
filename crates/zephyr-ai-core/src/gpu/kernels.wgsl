// zephyr-ai-core compute kernels.
//
// Bindings 0, 1, 2 and 4 are fixed-size windows of the same arena buffer
// (operand a, operand b, output, and optional auxiliary operand c such as fused
// matmul bias), each placed with its own dynamic offset. Binding 3 is one
// 48-byte parameter record inside the uniform ring, also bound with a dynamic
// offset. `a_off`, `b_off`, `out_off` and `ostride` (when used as `c_off`) are
// element offsets inside the respective window. Ops whose tensors do not fit
// one window are split by the host into several dispatches (chunks).
//
// Matmul dispatches may cover a block of rows and columns of the output:
// `m` x `n` is the block, `len` the row stride (the full column count) of B
// and the output. An unsplit matmul has `len == n`.
//
// Matmul dispatches may also cover a slice of the inner dimension (K-split):
// `k` is the slice depth and `ka` the row stride of A (the full K). The first
// slice of an output block writes its partial sums (`accumulate == 0`); every
// later slice adds its partial sums to the stored value (`accumulate == 1`).
// Slices of one block run as consecutive dispatches in the same queue, and
// each output element is written by exactly one invocation per dispatch.

struct Params {
    a_off: u32,
    b_off: u32,
    out_off: u32,
    // Element-wise: element count. Matmul: row stride of B and out.
    len: u32,
    m: u32,
    k: u32,
    n: u32,
    // Element-wise kernels: workgroups along x in the dispatch grid.
    groups_x: u32,
    // Matmul: row stride of A (full K; `k` may be a slice of it).
    ka: u32,
    // Matmul / reduce: 0 = store the result, 1 = combine it with the
    // stored value (add; max for reduce mode 1).
    accumulate: u32,
    // Reduce: 0 = sum, 1 = max, 2 = sum of exp(x - out[row]).
    // Matmul: 0 = plain matmul, 1 = fused + bias (from `tc`) + ReLU on final write.
    mode: u32,
    // Reduce: element stride between consecutive rows' outputs.
    // Matmul (mode == 1): element offset of bias inside `tc`.
    ostride: u32,
}

// All read_write: the same buffer may not be bound read-only and read-write
// in one dispatch.
@group(0) @binding(0) var<storage, read_write> ta: array<f32>;
@group(0) @binding(1) var<storage, read_write> tb: array<f32>;
@group(0) @binding(2) var<storage, read_write> tout: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var<storage, read_write> tc: array<f32>;

// Element-wise kernels use a 2D grid so more than 65535 x 64 elements fit:
// group g = wid.y * groups_x + wid.x covers elements [64g, 64g + 64).
// Groups past the last one needed return before the index is formed, so
// 64g + 63 never exceeds u32::MAX (p.len >= 1 is guaranteed by Shape).
fn ew_index(wid: vec3<u32>, lid: vec3<u32>) -> u32 {
    let g = wid.y * p.groups_x + wid.x;
    if (g > (p.len - 1u) / 64u) {
        return 0xffffffffu;
    }
    let i = g * 64u + lid.x;
    if (i >= p.len) {
        return 0xffffffffu;
    }
    return i;
}

@compute @workgroup_size(64)
fn add_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ew_index(wid, lid);
    if (i == 0xffffffffu) {
        return;
    }
    if (p.n == 0u) {
        tout[p.out_off + i] = ta[p.a_off + i] + tb[p.b_off + i];
    } else {
        let r = i / p.n;
        let c = i - r * p.n;
        let off = r * p.ka + c;
        tout[p.out_off + off] = ta[p.a_off + off] + tb[p.b_off + c];
    }
}

@compute @workgroup_size(64)
fn mul_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ew_index(wid, lid);
    if (i == 0xffffffffu) {
        return;
    }
    tout[p.out_off + i] = ta[p.a_off + i] * tb[p.b_off + i];
}

fn finish_matmul_cell(o: u32, c: u32, val: f32) {
    var v = select(val, tout[o] + val, p.accumulate != 0u);
    if (p.mode != 0u) {
        v = v + tc[p.ostride + c];
        v = select(v, 0.0, v < 0.0);
    }
    tout[o] = v;
}

// Naive row-major matmul: out[m x n] = a[m x k] * b[k x n].
// One invocation per output element; x = column, y = row.
@compute @workgroup_size(8, 8)
fn matmul_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    let row = gid.y;
    if (row >= p.m || col >= p.n) {
        return;
    }
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < p.k; t = t + 1u) {
        acc = acc + ta[p.a_off + row * p.ka + t] * tb[p.b_off + t * p.len + col];
    }
    let o = p.out_off + row * p.len + col;
    finish_matmul_cell(o, col, acc);
}

// Tiled row-major matmul: out[m x n] = a[m x k] * b[k x n].
//
// Each 16x16 workgroup computes a 64x64 output tile; each invocation keeps a
// 4x4 register block of accumulators for rows `ty + 16*i`, columns
// `tx + 16*j` (strided so neighbouring invocations touch neighbouring
// columns). K is walked in 16-wide steps through two shared-memory tiles:
//   tile_a: 64 x 16 f32 = 4096 bytes, tile_b: 16 x 64 f32 = 4096 bytes,
// 8192 bytes total, within the 16384-byte WebGPU default (16352 downlevel).
// 256 invocations = the default max_compute_invocations_per_workgroup.
// Loads outside m/k/n are replaced by 0.0, so edge tiles need no special case.
// The tile loop bound depends only on the uniform `p.k`, so both barriers are
// in uniform control flow; there is no early return.
const MM_TILE: u32 = 64u;
const MM_TK: u32 = 16u;
const MM_THREADS: u32 = 16u;
const MM_RB: u32 = 4u;

var<workgroup> tile_a: array<f32, 1024>; // [MM_TILE][MM_TK]
var<workgroup> tile_b: array<f32, 1024>; // [MM_TK][MM_TILE]

fn write_row4(r: u32, c0: u32, v: vec4<f32>) {
    if (r >= p.m) {
        return;
    }
    let row_off = p.out_off + r * p.len;
    if (c0 < p.n) {
        finish_matmul_cell(row_off + c0, c0, v.x);
    }
    if (c0 + 16u < p.n) {
        finish_matmul_cell(row_off + c0 + 16u, c0 + 16u, v.y);
    }
    if (c0 + 32u < p.n) {
        finish_matmul_cell(row_off + c0 + 32u, c0 + 32u, v.z);
    }
    if (c0 + 48u < p.n) {
        finish_matmul_cell(row_off + c0 + 48u, c0 + 48u, v.w);
    }
}

@compute @workgroup_size(16, 16)
fn matmul_tiled_main(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tx = lid.x;
    let ty = lid.y;
    let lin = ty * MM_THREADS + tx;
    let row0 = wid.y * MM_TILE;
    let col0 = wid.x * MM_TILE;

    var acc0 = vec4<f32>(0.0);
    var acc1 = vec4<f32>(0.0);
    var acc2 = vec4<f32>(0.0);
    var acc3 = vec4<f32>(0.0);

    let tiles = (p.k + MM_TK - 1u) / MM_TK;
    for (var t: u32 = 0u; t < tiles; t = t + 1u) {
        let k0 = t * MM_TK;
        // 1024 elements per tile / 256 invocations = 4 loads each.
        for (var l: u32 = 0u; l < 4u; l = l + 1u) {
            let e = lin + l * 256u;

            let ar = row0 + e / MM_TK;
            let ak = k0 + e % MM_TK;
            var av: f32 = 0.0;
            if (ar < p.m && ak < p.k) {
                av = ta[p.a_off + ar * p.ka + ak];
            }
            tile_a[e] = av;

            let bk = k0 + e / MM_TILE;
            let bc = col0 + e % MM_TILE;
            var bv: f32 = 0.0;
            if (bk < p.k && bc < p.n) {
                bv = tb[p.b_off + bk * p.len + bc];
            }
            tile_b[e] = bv;
        }
        workgroupBarrier();

        for (var kk: u32 = 0u; kk < MM_TK; kk = kk + 1u) {
            let b_base = kk * MM_TILE + tx;
            let b_vec = vec4<f32>(
                tile_b[b_base],
                tile_b[b_base + 16u],
                tile_b[b_base + 32u],
                tile_b[b_base + 48u],
            );
            let a0 = tile_a[ty * MM_TK + kk];
            let a1 = tile_a[(ty + 16u) * MM_TK + kk];
            let a2 = tile_a[(ty + 32u) * MM_TK + kk];
            let a3 = tile_a[(ty + 48u) * MM_TK + kk];
            acc0 = acc0 + a0 * b_vec;
            acc1 = acc1 + a1 * b_vec;
            acc2 = acc2 + a2 * b_vec;
            acc3 = acc3 + a3 * b_vec;
        }
        workgroupBarrier();
    }

    let c0 = col0 + tx;
    write_row4(row0 + ty, c0, acc0);
    write_row4(row0 + ty + 16u, c0, acc1);
    write_row4(row0 + ty + 32u, c0, acc2);
    write_row4(row0 + ty + 48u, c0, acc3);
}

// ReLU: x < 0 ? 0 : x. NaN and -0.0 pass through (as in the CPU reference),
// as far as the backend preserves them (WGSL lets implementations assume
// finite values).
@compute @workgroup_size(64)
fn relu_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ew_index(wid, lid);
    if (i == 0xffffffffu) {
        return;
    }
    let x = ta[p.a_off + i];
    tout[p.out_off + i] = select(x, 0.0, x < 0.0);
}

// Row reduction: one 64-invocation workgroup per row of the block. The block
// has `m` rows; this dispatch reduces columns [0, n) of each row (a column
// slice of a longer row when the host split it), rows are `ka` elements
// apart, and only `len` elements from `a_off` exist (the last row of a full
// reduction's first stage may be short; rows are never empty).
//
// Each invocation folds a strided subset of the row's slice, then the 64
// partials are combined by a tree in workgroup memory. Invocation 0 writes
// the row's result to tout[out_off + row * ostride] (+1 in mode 2) — storing
// it, or for later column slices (`accumulate == 1`) combining it with the
// stored partial.
//
// mode 0: sum. mode 1: max; every invocation starts from the row's first
// element (max is idempotent), so no -inf literal is needed. mode 2: sum of
// exp(x - m) with m = tout[out_off + row * ostride] (softmax pass 2; pass 1
// stored the row max there). Max uses WGSL max(), whose result for a NaN
// operand is backend-defined.
//
// Every invocation reaches every barrier: a workgroup past the last row
// (`row >= m`) skips the loads and the store instead of returning early. An
// early `return` followed by `workgroupBarrier()` is valid WGSL when the whole
// workgroup returns together, but it crashes WARP (the D3D12 software
// adapter, e.g. on GitHub's Windows runners) with an access violation at the
// first dispatch. The loop bound depends only on the workgroup id and the
// uniform params, and the barriers sit outside every branch, so all barriers
// are in uniform control flow.
const RED_WG: u32 = 64u;
var<workgroup> red_buf: array<f32, 64>;

@compute @workgroup_size(64)
fn reduce_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.y * p.groups_x + wid.x;
    let live = row < p.m;
    var o = 0u;
    var acc = 0.0;
    if (live) {
        let base = row * p.ka;
        var cols = 0u;
        if (base < p.len) {
            cols = min(p.n, p.len - base);
        }
        let a0 = p.a_off + base;
        o = p.out_off + row * p.ostride;
        var stat = 0.0;
        if (p.mode == 2u) {
            stat = tout[o];
        }
        if (p.mode == 1u) {
            acc = ta[a0];
        }
        let iters = (cols + RED_WG - 1u) / RED_WG;
        for (var t = 0u; t < iters; t = t + 1u) {
            let j = t * RED_WG + lid.x;
            if (j < cols) {
                let x = ta[a0 + j];
                if (p.mode == 0u) {
                    acc = acc + x;
                } else if (p.mode == 1u) {
                    acc = max(acc, x);
                } else {
                    acc = acc + exp(x - stat);
                }
            }
        }
    }
    red_buf[lid.x] = acc;
    workgroupBarrier();
    for (var s = RED_WG / 2u; s > 0u; s = s >> 1u) {
        if (lid.x < s) {
            let other = red_buf[lid.x + s];
            if (p.mode == 1u) {
                red_buf[lid.x] = max(red_buf[lid.x], other);
            } else {
                red_buf[lid.x] = red_buf[lid.x] + other;
            }
        }
        workgroupBarrier();
    }
    if (live && lid.x == 0u) {
        var r = red_buf[0];
        var dst = o;
        if (p.mode == 2u) {
            dst = o + 1u;
        }
        if (p.accumulate != 0u) {
            if (p.mode == 1u) {
                r = max(tout[dst], r);
            } else {
                r = tout[dst] + r;
            }
        }
        tout[dst] = r;
    }
}

// Softmax pass 3, element-wise over a block of `m` rows x `n` columns
// (`len` = m * n; rows `ka` apart in the input and the output): out =
// exp(x - max) / sum with (max, sum) = tb[b_off + 2 * row + {0, 1}] from
// passes 1 and 2.
@compute @workgroup_size(64)
fn softmax_norm_main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let i = ew_index(wid, lid);
    if (i == 0xffffffffu) {
        return;
    }
    let r = i / p.n;
    let c = i - r * p.n;
    let x = ta[p.a_off + r * p.ka + c];
    let m = tb[p.b_off + 2u * r];
    let s = tb[p.b_off + 2u * r + 1u];
    tout[p.out_off + r * p.ka + c] = exp(x - m) / s;
}
