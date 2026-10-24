// uae-core compute kernels.
//
// Bindings 0, 1 and 2 are fixed-size windows of the same arena buffer, one
// per tensor (operand a, operand b, output), each placed with its own dynamic
// offset. Binding 3 is one 48-byte parameter record inside the uniform ring,
// also bound with a dynamic offset. `a_off`, `b_off` and `out_off` are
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
    // Matmul: 0 = store the result, 1 = add it to the stored value.
    accumulate: u32,
    pad0: u32,
    pad1: u32,
}

// All read_write: the same buffer may not be bound read-only and read-write
// in one dispatch.
@group(0) @binding(0) var<storage, read_write> ta: array<f32>;
@group(0) @binding(1) var<storage, read_write> tb: array<f32>;
@group(0) @binding(2) var<storage, read_write> tout: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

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
    tout[p.out_off + i] = ta[p.a_off + i] + tb[p.b_off + i];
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
    if (p.accumulate != 0u) {
        tout[o] = tout[o] + acc;
    } else {
        tout[o] = acc;
    }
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

    var acc: array<f32, 16>;
    for (var z: u32 = 0u; z < 16u; z = z + 1u) {
        acc[z] = 0.0;
    }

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
            var a_reg: array<f32, 4>;
            var b_reg: array<f32, 4>;
            for (var i: u32 = 0u; i < MM_RB; i = i + 1u) {
                a_reg[i] = tile_a[(ty + i * MM_THREADS) * MM_TK + kk];
                b_reg[i] = tile_b[kk * MM_TILE + tx + i * MM_THREADS];
            }
            for (var i: u32 = 0u; i < MM_RB; i = i + 1u) {
                for (var j: u32 = 0u; j < MM_RB; j = j + 1u) {
                    acc[i * MM_RB + j] = acc[i * MM_RB + j] + a_reg[i] * b_reg[j];
                }
            }
        }
        workgroupBarrier();
    }

    for (var i: u32 = 0u; i < MM_RB; i = i + 1u) {
        let r = row0 + ty + i * MM_THREADS;
        if (r < p.m) {
            for (var j: u32 = 0u; j < MM_RB; j = j + 1u) {
                let c = col0 + tx + j * MM_THREADS;
                if (c < p.n) {
                    let o = p.out_off + r * p.len + c;
                    if (p.accumulate != 0u) {
                        tout[o] = tout[o] + acc[i * MM_RB + j];
                    } else {
                        tout[o] = acc[i * MM_RB + j];
                    }
                }
            }
        }
    }
}
