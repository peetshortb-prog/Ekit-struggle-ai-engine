// uae-core compute kernels.
//
// Binding 0 is one ring segment of the arena, bound with a dynamic offset.
// Binding 1 is one 32-byte parameter record inside the uniform ring, also
// bound with a dynamic offset. All tensor offsets in `Params` are element
// offsets relative to the start of the bound segment.

struct Params {
    a_off: u32,
    b_off: u32,
    out_off: u32,
    len: u32,
    m: u32,
    k: u32,
    n: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> arena: array<f32>;
@group(0) @binding(1) var<uniform> p: Params;

@compute @workgroup_size(64)
fn add_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) {
        return;
    }
    arena[p.out_off + i] = arena[p.a_off + i] + arena[p.b_off + i];
}

@compute @workgroup_size(64)
fn mul_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.len) {
        return;
    }
    arena[p.out_off + i] = arena[p.a_off + i] * arena[p.b_off + i];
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
        acc = acc + arena[p.a_off + row * p.k + t] * arena[p.b_off + t * p.n + col];
    }
    arena[p.out_off + row * p.n + col] = acc;
}
