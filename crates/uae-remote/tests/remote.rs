//! Out-of-process engine tests: a real `uae-host` child per test.
//!
//! Tests run one at a time (`SERIAL`) so hosts do not compete for the CPU
//! (software adapters) and timings stay meaningful. A test skips (prints
//! `SKIP`) only when the host reports no adapter and `UAE_REQUIRE_GPU` is not
//! `1`. Timings are printed as data; the only timing assertions are generous
//! safety bounds (no client call may block for 1 s, host loss must be
//! detected within 5 s).

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use uae_core::gpu::{
    ContextOptions, GpuEngine, MatmulKernel, PlanOptions, RingConfig, SliceOptions,
};
use uae_core::graph::CpuExecutor;
use uae_core::{Graph, Shape};
use uae_remote::client::LostReason;
use uae_remote::proto::{code, req};
use uae_remote::{PrepareOpts, RemoteEngine, RemoteError, RemoteOptions, RemoteTicket};

static SERIAL: Mutex<()> = Mutex::new(());

/// Generous bound for any single non-blocking client call. The calls never
/// wait for the host (whose waits are bounded by multi-second timeouts);
/// this only catches such a wait. Single samples of tens of ms happen when a
/// loaded CI runner deschedules the polling thread (79 ms seen on Windows
/// with p99 0.4 us), so the bound is far above that.
const CALL_BOUND: Duration = Duration::from_secs(1);
/// Generous bound for noticing a dead or hung host.
const LOSS_BOUND: Duration = Duration::from_secs(5);

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn host_path() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_uae-host"))
}

fn spawn(o: RemoteOptions) -> Option<RemoteEngine> {
    let o = RemoteOptions {
        host_path: Some(host_path()),
        ..o
    };
    let t0 = Instant::now();
    match RemoteEngine::spawn(o) {
        Ok(r) => {
            println!(
                "GPU adapter: {} (remote host pid {:?}, started in {:.1} ms)",
                r.adapter(),
                r.host_pid(),
                t0.elapsed().as_secs_f64() * 1e3
            );
            Some(r)
        }
        Err(RemoteError::Host {
            code: code::NO_ADAPTER,
            message,
        }) if std::env::var("UAE_REQUIRE_GPU").as_deref() != Ok("1") => {
            println!("SKIP: no GPU adapter in the host ({message})");
            None
        }
        Err(e) => panic!("cannot start uae-host: {e}"),
    }
}

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

/// y = relu(a @ b + bias) * c + bias, plus q = relu(a @ b + bias) * c as a second output.
fn graph(m: u32, k: u32, n: u32) -> Graph {
    let mut g = Graph::new();
    let a = g.input(Shape::matrix(m, k).unwrap()).unwrap();
    let b = g.input(Shape::matrix(k, n).unwrap()).unwrap();
    let c = g.input(Shape::matrix(m, n).unwrap()).unwrap();
    let bias = g.input(Shape::new(&[n]).unwrap()).unwrap();
    let p = g.matmul_bias_relu(a, b, bias).unwrap();
    let q = g.mul(p, c).unwrap();
    let y = g.add_bias(q, bias).unwrap();
    g.mark_output(y).unwrap();
    g.mark_output(q).unwrap();
    g
}

struct Case {
    g: Graph,
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    bias: Vec<f32>,
    mn: usize,
}

impl Case {
    fn new(m: u32, k: u32, n: u32) -> Self {
        let (mu, ku, nu) = (m as usize, k as usize, n as usize);
        Case {
            g: graph(m, k, n),
            a: data(mu * ku, 1),
            b: data(ku * nu, 2),
            c: data(mu * nu, 3),
            bias: data(nu, 4),
            mn: mu * nu,
        }
    }
    fn inputs(&self) -> [&[f32]; 4] {
        [&self.a, &self.b, &self.c, &self.bias]
    }
    fn cpu(&self) -> (Vec<f32>, Vec<f32>) {
        let (mut y, mut p) = (vec![0.0; self.mn], vec![0.0; self.mn]);
        CpuExecutor::new(&self.g)
            .unwrap()
            .run(&self.g, &self.inputs(), &mut [&mut y, &mut p])
            .unwrap();
        (y, p)
    }
}

fn max_rel_err(got: &[f32], want: &[f32]) -> f32 {
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f32::max)
}

/// Spin on `poll` (recording each call's duration) until ready.
fn wait(r: &mut RemoteEngine, t: RemoteTicket, poll_ns: &mut Vec<u64>) {
    let t0 = Instant::now();
    loop {
        let c = Instant::now();
        let done = r.poll(t).expect("poll");
        poll_ns.push(c.elapsed().as_nanos() as u64);
        if done {
            return;
        }
        assert!(
            t0.elapsed() < Duration::from_secs(120),
            "job did not finish"
        );
        // Yield rather than spin so the host (and a software adapter's
        // worker threads) get the CPU on small CI runners.
        std::thread::yield_now();
    }
}

/// (p50, p99, max) of nanosecond samples, in microseconds.
fn pct(v: &mut [u64]) -> (f64, f64, f64) {
    v.sort_unstable();
    let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize] as f64 / 1e3;
    (at(0.5), at(0.99), at(1.0))
}

#[test]
fn remote_results_match_in_process() {
    let _s = serial();
    let Some(mut r) = spawn(RemoteOptions::default()) else {
        return;
    };
    let mut eng = GpuEngine::new_headless(&ContextOptions::default(), RingConfig::default())
        .expect("in-process engine");
    for &(m, k, n) in &[(1u32, 1u32, 1u32), (37, 19, 53), (128, 64, 96)] {
        let case = Case::new(m, k, n);
        let (cy, cp) = case.cpu();
        for kernel in [MatmulKernel::Naive, MatmulKernel::Tiled] {
            // Unsliced plans: identical kernels and dispatches in both
            // processes, so results must be bit-identical.
            let po = PlanOptions { matmul: kernel };
            let local = eng.prepare_with(&case.g, po).unwrap();
            let (mut ly, mut lp) = (vec![0.0; case.mn], vec![0.0; case.mn]);
            eng.run(&local, &case.inputs(), &mut [&mut ly, &mut lp])
                .unwrap();
            let plan = r
                .prepare(
                    &case.g,
                    PrepareOpts {
                        matmul: kernel,
                        slice: None,
                        cap_ns: 0,
                    },
                )
                .unwrap();
            let t = r.submit(plan, &case.inputs()).unwrap();
            wait(&mut r, t, &mut Vec::new());
            let (mut ry, mut rp) = (vec![0.0; case.mn], vec![0.0; case.mn]);
            r.read(plan, t, &mut [&mut ry, &mut rp]).unwrap();
            assert!(
                ry.iter().zip(&ly).all(|(a, b)| a.to_bits() == b.to_bits()),
                "{m}x{k}x{n} {kernel:?}: remote y differs from in-process"
            );
            assert!(rp.iter().zip(&lp).all(|(a, b)| a.to_bits() == b.to_bits()));
            let e = max_rel_err(&ry, &cy).max(max_rel_err(&rp, &cp));
            assert!(e < 1e-4, "remote vs CPU rel err {e}");

            // Sliced + capped plans: the cut depends on each process's cost
            // model calibration (K-splits are not bit-identical), so compare
            // to the CPU reference with a rounding tolerance.
            let sliced = r
                .prepare(
                    &case.g,
                    PrepareOpts {
                        matmul: kernel,
                        slice: Some(SliceOptions {
                            max_elementwise_elems: 1024,
                            max_matmul_macs: 65536,
                        }),
                        cap_ns: 500_000,
                    },
                )
                .unwrap();
            let t = r.submit(sliced, &case.inputs()).unwrap();
            wait(&mut r, t, &mut Vec::new());
            r.read(sliced, t, &mut [&mut ry, &mut rp]).unwrap();
            let e = max_rel_err(&ry, &cy).max(max_rel_err(&rp, &cp));
            assert!(e < 1e-4, "remote capped vs CPU rel err {e}");
            r.destroy_plan(plan).unwrap();
            r.destroy_plan(sliced).unwrap();
            println!(
                "match {m}x{k}x{n} {kernel:?}: bit-identical unsliced, capped rel err {e:.2e}"
            );
        }
    }
}

/// Row ops (ABI 6) through the helper process: relu, softmax and the four
/// reductions of one input.
#[test]
fn remote_row_ops_match_in_process() {
    let _s = serial();
    let Some(mut r) = spawn(RemoteOptions::default()) else {
        return;
    };
    let mut eng = GpuEngine::new_headless(&ContextOptions::default(), RingConfig::default())
        .expect("in-process engine");
    for &(m, n) in &[(1u32, 1u32), (5, 63), (64, 300), (3, 5000)] {
        let mut g = Graph::new();
        let x = g.input(Shape::matrix(m, n).unwrap()).unwrap();
        let outs = [
            g.relu(x).unwrap(),
            g.softmax(x).unwrap(),
            g.sum_last(x).unwrap(),
            g.max_last(x).unwrap(),
            g.sum_all(x).unwrap(),
            g.max_all(x).unwrap(),
        ];
        for &v in &outs {
            g.mark_output(v).unwrap();
        }
        let (mu, nu) = (m as usize, n as usize);
        let sizes = [mu * nu, mu * nu, mu, mu, 1, 1];
        let xv = data(mu * nu, 7);
        let ins: [&[f32]; 1] = [&xv];
        let alloc = || -> Vec<Vec<f32>> { sizes.iter().map(|&s| vec![0.0; s]).collect() };
        let run_cpu = {
            let mut o = alloc();
            let mut refs: Vec<&mut [f32]> = o.iter_mut().map(|v| v.as_mut_slice()).collect();
            CpuExecutor::new(&g)
                .unwrap()
                .run(&g, &ins, &mut refs)
                .unwrap();
            o
        };
        let local = eng.prepare(&g).unwrap();
        let mut lo = alloc();
        {
            let mut refs: Vec<&mut [f32]> = lo.iter_mut().map(|v| v.as_mut_slice()).collect();
            eng.run(&local, &ins, &mut refs).unwrap();
        }
        for (slice, cap_ns) in [
            (None, 0),
            (
                Some(SliceOptions {
                    max_elementwise_elems: 1024,
                    max_matmul_macs: 65536,
                }),
                500_000,
            ),
        ] {
            let plan = r
                .prepare(
                    &g,
                    PrepareOpts {
                        matmul: MatmulKernel::Tiled,
                        slice,
                        cap_ns,
                    },
                )
                .unwrap();
            let t = r.submit(plan, &ins).unwrap();
            wait(&mut r, t, &mut Vec::new());
            let mut ro = alloc();
            {
                let mut refs: Vec<&mut [f32]> = ro.iter_mut().map(|v| v.as_mut_slice()).collect();
                r.read(plan, t, &mut refs).unwrap();
            }
            for i in 0..outs.len() {
                if slice.is_none() {
                    // Same plan in both processes: bit-identical.
                    assert!(
                        ro[i]
                            .iter()
                            .zip(&lo[i])
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{m}x{n} output {i}: remote differs from in-process"
                    );
                }
                let e = max_rel_err(&ro[i], &run_cpu[i]);
                assert!(
                    e < 1e-4,
                    "{m}x{n} output {i} sliced={}: rel err {e}",
                    slice.is_some()
                );
            }
            r.destroy_plan(plan).unwrap();
        }
        println!("row ops {m}x{n}: remote matches in-process (bit-identical) and CPU (sliced)");
    }
}

#[test]
fn client_call_latency_and_overhead() {
    let _s = serial();
    let Some(mut r) = spawn(RemoteOptions::default()) else {
        return;
    };
    let mut eng = GpuEngine::new_headless(&ContextOptions::default(), RingConfig::default())
        .expect("in-process engine");
    let case = Case::new(128, 64, 96);
    let po = PlanOptions::default();
    let local = eng.prepare_with(&case.g, po).unwrap();
    let plan = r
        .prepare(
            &case.g,
            PrepareOpts {
                matmul: MatmulKernel::Tiled,
                slice: None,
                cap_ns: 0,
            },
        )
        .unwrap();
    let (mut y, mut p) = (vec![0.0; case.mn], vec![0.0; case.mn]);
    const JOBS: usize = 200;
    let (mut sub, mut rd, mut job, mut host, mut inproc) = (
        Vec::with_capacity(JOBS),
        Vec::with_capacity(JOBS),
        Vec::with_capacity(JOBS),
        Vec::with_capacity(JOBS),
        Vec::with_capacity(JOBS),
    );
    let mut polls = Vec::with_capacity(JOBS * 1000);
    for i in 0..JOBS + 5 {
        let t0 = Instant::now();
        let t = r.submit(plan, &case.inputs()).unwrap();
        let t1 = Instant::now();
        let mut ps = Vec::new();
        wait(&mut r, t, &mut ps);
        let t2 = Instant::now();
        r.read(plan, t, &mut [&mut y, &mut p]).unwrap();
        let t3 = Instant::now();
        let l0 = Instant::now();
        eng.run(&local, &case.inputs(), &mut [&mut y, &mut p])
            .unwrap();
        let l1 = l0.elapsed();
        if i >= 5 {
            sub.push((t1 - t0).as_nanos() as u64);
            rd.push((t3 - t2).as_nanos() as u64);
            job.push((t3 - t0).as_nanos() as u64);
            host.push(r.last_host_ns());
            inproc.push(l1.as_nanos() as u64);
            polls.extend_from_slice(&ps);
        }
    }
    let (s, pl, rdp) = (pct(&mut sub), pct(&mut polls), pct(&mut rd));
    let (j, h, l) = (pct(&mut job), pct(&mut host), pct(&mut inproc));
    println!(
        "remote client calls (us, p50/p99/max): submit {:.1}/{:.1}/{:.1}  poll {:.2}/{:.2}/{:.1} ({} calls)  read {:.1}/{:.1}/{:.1}",
        s.0, s.1, s.2, pl.0, pl.1, pl.2, polls.len(), rdp.0, rdp.1, rdp.2
    );
    println!(
        "128x64x96 job (us, p50/p99/max): remote submit->read {:.0}/{:.0}/{:.0}, host-side {:.0}/{:.0}/{:.0}, in-process run {:.0}/{:.0}/{:.0}; remote overhead p50 {:.0} us",
        j.0, j.1, j.2, h.0, h.1, h.2, l.0, l.1, l.2, j.0 - l.0
    );
    for (name, v) in [("submit", s.2), ("poll", pl.2), ("read", rdp.2)] {
        assert!(
            v < CALL_BOUND.as_secs_f64() * 1e6,
            "{name} blocked {v:.0} us (bound {CALL_BOUND:?})"
        );
    }
}

/// A job big enough to be mid-flight for a while: one dispatch per host tick.
fn long_job(r: &mut RemoteEngine) -> (Case, uae_remote::RemotePlan) {
    let case = Case::new(512, 512, 512);
    let plan = r
        .prepare(
            &case.g,
            PrepareOpts {
                matmul: MatmulKernel::Tiled,
                slice: Some(SliceOptions {
                    max_elementwise_elems: 16384,
                    max_matmul_macs: 1 << 19,
                }),
                cap_ns: 0,
            },
        )
        .unwrap();
    (case, plan)
}

fn long_opts() -> RemoteOptions {
    RemoteOptions {
        ring: RingConfig {
            max_dispatches: 2048,
            ..RingConfig::default()
        },
        tick_budget: Duration::ZERO,
        ..RemoteOptions::default()
    }
}

fn os_kill(pid: u32) {
    #[cfg(unix)]
    {
        let st = std::process::Command::new("kill")
            .args(["-9", &pid.to_string()])
            .status();
        assert!(st.expect("run kill").success(), "kill failed");
    }
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut std::ffi::c_void;
            fn TerminateProcess(proc: *mut std::ffi::c_void, code: u32) -> i32;
            fn CloseHandle(h: *mut std::ffi::c_void) -> i32;
        }
        const PROCESS_TERMINATE: u32 = 0x0001;
        // SAFETY: Standard Win32 calls on a handle checked for null and closed before return.
        let ok = unsafe {
            let h = OpenProcess(PROCESS_TERMINATE, 0, pid);
            assert!(!h.is_null(), "OpenProcess({pid}) failed");
            let r = TerminateProcess(h, 1);
            CloseHandle(h);
            r != 0
        };
        assert!(ok, "TerminateProcess({pid}) failed");
    }
}

/// Poll until `HostLost`; returns (time to detect, longest poll call).
fn until_lost(r: &mut RemoteEngine, t: RemoteTicket) -> (Duration, Duration, LostReason) {
    let t0 = Instant::now();
    let mut worst = Duration::ZERO;
    loop {
        let c = Instant::now();
        let res = r.poll(t);
        worst = worst.max(c.elapsed());
        match res {
            Err(RemoteError::HostLost(why)) => return (t0.elapsed(), worst, why),
            Ok(_) => {}
            Err(e) => panic!("unexpected poll error {e}"),
        }
        assert!(
            t0.elapsed() < LOSS_BOUND,
            "host loss not detected in {LOSS_BOUND:?}"
        );
        std::thread::sleep(Duration::from_micros(100));
    }
}

fn check_job(r: &mut RemoteEngine, case: &Case, plan: uae_remote::RemotePlan) {
    let (cy, cp) = case.cpu();
    let t = r.submit(plan, &case.inputs()).unwrap();
    wait(r, t, &mut Vec::new());
    let (mut y, mut p) = (vec![0.0; case.mn], vec![0.0; case.mn]);
    r.read(plan, t, &mut [&mut y, &mut p]).unwrap();
    let e = max_rel_err(&y, &cy).max(max_rel_err(&p, &cp));
    assert!(e < 1e-4, "rel err {e}");
}

#[test]
fn hard_kill_mid_job_then_respawn() {
    let _s = serial();
    let Some(mut r) = spawn(long_opts()) else {
        return;
    };
    let (case, plan) = long_job(&mut r);
    // Baseline job duration.
    let t0 = Instant::now();
    check_job(&mut r, &case, plan);
    println!(
        "long job (512^3, one dispatch per host tick) takes {:.1} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
    for (round, external) in [(0, true), (1, false)] {
        let t = r.submit(plan, &case.inputs()).unwrap();
        // Let the host start working on it.
        let s = Instant::now();
        while s.elapsed() < Duration::from_millis(2) {
            assert!(!r.poll(t).unwrap(), "job finished before the kill");
        }
        let pid = r.host_pid().unwrap();
        let k = Instant::now();
        if external {
            os_kill(pid);
        } else {
            r.kill_host();
        }
        let kill_cmd = k.elapsed();
        let (detect, worst, why) = until_lost(&mut r, t);
        println!(
            "round {round}: {} kill of pid {pid} mid-job ({:.1} ms for the kill call): HostLost ({why}) {:.2} ms after it, longest poll {:.1} us",
            if external { "external OS" } else { "kill_host()" },
            kill_cmd.as_secs_f64() * 1e3,
            detect.as_secs_f64() * 1e3,
            worst.as_secs_f64() * 1e6
        );
        assert!(worst < CALL_BOUND);
        // Every call keeps reporting HostLost, never hangs.
        assert!(matches!(
            r.submit(plan, &case.inputs()),
            Err(RemoteError::HostLost(_))
        ));
        assert!(matches!(r.check(), Err(RemoteError::HostLost(_))));
        let rs = Instant::now();
        r.respawn().expect("respawn");
        println!(
            "round {round}: respawn (new host + engine + re-prepare) took {:.1} ms",
            rs.elapsed().as_secs_f64() * 1e3
        );
        // Old ticket is dead; the same plan id works on the new host.
        assert!(matches!(r.poll(t), Err(RemoteError::InvalidTicket)));
        check_job(&mut r, &case, plan);
    }
    assert_eq!(r.respawns(), 2);
}

#[test]
fn injected_host_faults_are_reported() {
    let _s = serial();
    for fault in ["panic", "abort", "hang"] {
        let o = RemoteOptions {
            test_fault: Some(fault.into()),
            heartbeat_timeout: Duration::from_millis(500),
            ..RemoteOptions::default()
        };
        let Some(mut r) = spawn(o) else {
            return;
        };
        let case = Case::new(16, 8, 4);
        let plan = r
            .prepare(
                &case.g,
                PrepareOpts {
                    matmul: MatmulKernel::Tiled,
                    slice: None,
                    cap_ns: 0,
                },
            )
            .unwrap();
        let t = r.submit(plan, &case.inputs()).unwrap();
        let (detect, worst, why) = until_lost(&mut r, t);
        println!(
            "fault {fault}: HostLost ({why}, {why:?}) after {:.1} ms, longest poll {:.1} us",
            detect.as_secs_f64() * 1e3,
            worst.as_secs_f64() * 1e6
        );
        assert!(worst < CALL_BOUND);
        match fault {
            "hang" => assert_eq!(why, LostReason::Heartbeat),
            // A crashing host may stay alive past the 500 ms heartbeat window
            // before it exits: SIGABRT may write a core dump first (apport /
            // systemd-coredump on CI runners), and on Windows a panic goes
            // through Windows Error Reporting. Either path is a correct loss
            // detection.
            _ => assert!(matches!(why, LostReason::Exited(_) | LostReason::Heartbeat)),
        }
        r.set_test_fault(None);
        r.respawn().expect("respawn");
        check_job(&mut r, &case, plan);
    }
}

#[test]
fn host_survives_malformed_requests() {
    let _s = serial();
    let Some(mut r) = spawn(RemoteOptions {
        ctrl_bytes: 64 << 10,
        ..RemoteOptions::default()
    }) else {
        return;
    };
    let case = Case::new(8, 4, 2);
    let good = r
        .prepare(
            &case.g,
            PrepareOpts {
                matmul: MatmulKernel::Naive,
                slice: None,
                cap_ns: 0,
            },
        )
        .unwrap();
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let (mut ok, mut rejected) = (0u32, 0u32);
    for i in 0..400 {
        let kind = [
            req::INIT,
            req::PREPARE,
            req::SUBMIT,
            req::DESTROY_PLAN,
            0,
            77,
        ][i % 6];
        let len = (rnd() % 96) as usize;
        let mut payload: Vec<u8> = (0..len).map(|_| rnd() as u8).collect();
        if kind == req::DESTROY_PLAN && i % 12 == 3 {
            // A well-formed destroy of a plan that does not exist.
            payload = 63u32.to_le_bytes().to_vec();
        }
        // Sometimes lie about the length (beyond the control region).
        let claimed = if i % 10 == 0 {
            [u32::MAX, (64 << 10) + 1, 1 << 30][i % 3]
        } else {
            payload.len() as u32
        };
        match r.debug_raw_request(kind, &payload, claimed) {
            Ok(_) => ok += 1,
            Err(RemoteError::Host { .. }) => rejected += 1,
            Err(e) => panic!("request {i} (kind {kind}): {e}"),
        }
    }
    println!("host fuzz: {rejected} malformed requests rejected, {ok} accepted, host alive");
    assert!(rejected > 350);
    r.check().expect("host still alive");
    check_job(&mut r, &case, good);
}

#[test]
fn brain_same_results_in_process_tick_and_remote() {
    let _s = serial();
    let ring = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 32 * 1024,
        upload_bytes: 16 * 1024,
        readback_bytes: 8 * 1024,
        max_dispatches: 64,
    };
    let Ok(mut inproc) = GpuEngine::new_headless(&ContextOptions::default(), ring) else {
        return;
    };
    let Some(mut remote) = spawn(RemoteOptions {
        ring,
        data_bytes: 32 * 1024,
        ..RemoteOptions::default()
    }) else {
        return;
    };

    // 3-layer brain: 4 -> 8 -> 6 -> 3
    let w_len = (4 * 8 + 8) + (8 * 6 + 6) + (6 * 3 + 3);
    let mut weights: Vec<f32> = (0..w_len)
        .map(|i| (((i * 17 + 5) % 23) as f32 - 11.0) / 16.0)
        .collect();
    // Action 1 has a +20.0 bias so raw score is ~1.0 before masking.
    weights[w_len - 3] = 0.0;
    weights[w_len - 2] = 20.0;
    weights[w_len - 1] = 0.5;

    let brain = uae_core::Brain::new(
        1,
        1,
        uae_core::brain::BRAIN_MAX_ABI_VERSION,
        vec!["hp".into(), "ammo".into(), "cover".into(), "threat".into()],
        vec!["hold".into(), "masked_ult".into(), "advance".into()],
        &[8, 6],
        weights,
        1,
        0.50,
        0,
    )
    .unwrap();
    let brain = uae_core::Brain::from_bytes(&brain.to_bytes()).unwrap();

    let max_b = brain.max_batch_with_data(&ring, Some(32 * 1024));
    assert!(max_b >= 16);
    let b = 16u32;
    let g = brain.build_graph(b).unwrap();

    let inproc_plan = inproc.prepare(&g).unwrap();
    assert_eq!(inproc_plan.fused_ops(), 2);
    let remote_plan = remote
        .prepare(
            &g,
            PrepareOpts {
                matmul: MatmulKernel::Tiled,
                slice: None,
                cap_ns: 0,
            },
        )
        .unwrap();

    let features: Vec<f32> = (0..b * brain.feature_count())
        .map(|i| (((i * 13 + 3) % 19) as f32 - 9.0) * 0.125)
        .collect();
    let mut mask = vec![1.0f32; (b * brain.action_count()) as usize];
    for r in 0..b as usize {
        if r % 2 == 0 {
            mask[r * 3 + 1] = 0.0; // mask out action 1 (+20.0 bias)
        }
        if r == 4 {
            mask[r * 3] = 0.0; // also mask out safe action 0 on row 4
        }
    }

    let mut cpu_scores = vec![0.0f32; (b * brain.action_count()) as usize];
    let mut cpu_actions = vec![0u32; b as usize];
    brain
        .eval_cpu(&features, &mask, &mut cpu_scores, &mut cpu_actions, b)
        .unwrap();

    let mut bound: [&[f32]; 16] = [&[]; 16];
    let n_in = brain.bind_inputs(&features, &mask, b, &mut bound).unwrap();

    // 1. In-process budgeted `tick`:
    let mut inproc_scores = vec![0.0f32; (b * brain.action_count()) as usize];
    let mut inproc_actions = vec![99u32; b as usize];
    let t_in = inproc
        .submit_budgeted(&inproc_plan, &bound[..n_in])
        .unwrap();
    while !inproc.poll_async(t_in).unwrap() {
        inproc.tick(Duration::from_micros(200)).unwrap();
    }
    inproc
        .read_async(&inproc_plan, t_in, &mut [&mut inproc_scores])
        .unwrap();
    brain
        .select_actions(&mask, &mut inproc_scores, &mut inproc_actions, b)
        .unwrap();

    // 2. Out-of-process `uae-remote`:
    let mut remote_scores = vec![0.0f32; (b * brain.action_count()) as usize];
    let mut remote_actions = vec![99u32; b as usize];
    let t_rem = remote.submit(remote_plan, &bound[..n_in]).unwrap();
    let mut poll_ns = Vec::new();
    wait(&mut remote, t_rem, &mut poll_ns);
    remote
        .read(remote_plan, t_rem, &mut [&mut remote_scores])
        .unwrap();
    brain
        .select_actions(&mask, &mut remote_scores, &mut remote_actions, b)
        .unwrap();

    for i in 0..cpu_scores.len() {
        assert!(
            (inproc_scores[i] - cpu_scores[i]).abs() <= 1e-5,
            "inproc vs cpu at {i}: {} != {}",
            inproc_scores[i],
            cpu_scores[i]
        );
        assert!(
            (remote_scores[i] - inproc_scores[i]).abs() <= 1e-6,
            "remote vs inproc at {i}: {} != {}",
            remote_scores[i],
            inproc_scores[i]
        );
    }
    assert_eq!(inproc_actions, cpu_actions);
    assert_eq!(remote_actions, inproc_actions);
    assert_eq!(
        remote_actions[4], 2,
        "masked actions 0 and 1 must never win"
    );
}

/// Build-order step 2, "same file through uae-remote": the shipped text brain
/// and adapter run in the host's CPU thinker and give the same ids, scores
/// and traces as the in-process thinker; a bad edit gives the same plain
/// error; the brain survives a respawn; THINK is refused while a GPU job is
/// in flight.
#[test]
fn text_brain_cpu_thinker_same_results_in_process_and_remote() {
    use uae_core::{
        apply_decisions, Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter,
        TraceEntry, NO_ID,
    };
    let _g = serial();
    let brain_txt = include_str!("../../../examples/sample_role.brain");
    let adapter_txt = include_str!("../../../examples/sample_role.adapter");
    let brain = Brain::from_text(brain_txt).unwrap();
    let adapter = ObservationAdapter::from_text(adapter_txt, &brain).unwrap();
    let fields = adapter.num_fields() as usize;
    let verbs = brain.action_count() as usize;
    const ROWS: usize = 48;
    let raw: Vec<f32> = (0..ROWS * fields)
        .map(|i| match i % 13 {
            3 => f32::NAN,
            _ => ((i * 37) % 101) as f32 * 0.5,
        })
        .collect();
    let mut raw = raw;
    raw[3 * fields] = f32::INFINITY; // row 3 is corrupt
    let mask: Vec<f32> = (0..ROWS * verbs)
        .map(|i| {
            if i % 5 == 3 || (i / verbs == 9) {
                0.0
            } else {
                1.0
            }
        })
        .collect();
    let cands: Vec<NpcCandidates> = (0..ROWS)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: 1000 + r as u32,
                interrupt: (r % 11 == 0) as u32,
                trace_sample: (r % 3 == 0) as u32,
                goal_id: r as u32 % 4,
                last_verb_id: if r % 4 == 0 {
                    NO_ID
                } else {
                    (r % verbs) as u32
                },
                target_mask: if r == 5 { 0 } else { 0b111 },
                waypoint_mask: 0b11,
                ..NpcCandidates::default()
            };
            c.target_ids = [7, 8, 9, 0, 0, 0, 0, 0];
            c.target_scores = [0.1, (r % 3) as f32, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
            c.waypoint_ids = [50, 51, 0, 0, 0, 0, 0, 0];
            c.waypoint_costs = [(r % 2) as f32, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            // The legal list for this row (row 9: nothing legal), in reverse order
            // so verb_id (index) differs from action_id; targets carry features.
            let legal: Vec<u32> = (0..verbs)
                .rev()
                .filter(|&v| mask[r * verbs + v] > 0.0)
                .map(|v| v as u32)
                .collect();
            c.legal_count = legal.len() as u32;
            c.legal_verbs[..legal.len()].copy_from_slice(&legal);
            for (k, f) in c.target_features.iter_mut().enumerate() {
                *f = ((r + k) % 7) as f32 * 0.5;
            }
            c
        })
        .collect();
    let prev = Decision {
        verb_id: 2,
        action_id: 2,
        target_id: 3,
        waypoint_id: 4,
        score: 0.25,
    };

    // In-process reference.
    let mut th = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
    let mut local = vec![prev; ROWS];
    let local_rep = th
        .think_batch(
            &brain,
            77,
            Some(&adapter),
            &raw,
            fields,
            &cands,
            &mut local,
            ROWS as u32,
        )
        .unwrap();
    let local_tr = th.traces().to_vec();
    assert!(local_rep.rows_failed >= 1 && local_rep.rows_no_legal >= 1);

    let Some(mut r) = spawn(long_opts()) else {
        return;
    };
    // A bad edit is refused with the same plain message, before it is sent.
    let bad = brain_txt.replace("feature ammo_ratio 2.0", "feature mana 2.0");
    match r.load_brain(&bad, Some(adapter_txt), ROWS as u32, ROWS as u32) {
        Err(RemoteError::Host { message, .. }) => {
            assert!(message.contains("unknown feature 'mana'"), "{message}")
        }
        other => panic!("bad brain must be refused, got {other:?}"),
    }
    let rb = r
        .load_brain(brain_txt, Some(adapter_txt), ROWS as u32, ROWS as u32)
        .unwrap();

    let check = |r: &mut RemoteEngine, sv: u64| {
        let mut remote = vec![prev; ROWS];
        let mut traces = vec![TraceEntry::default(); ROWS];
        let (rep, n) = r
            .think(rb, sv, &raw, &cands, &mut remote, &mut traces)
            .unwrap();
        assert_eq!(rep.state_version, sv);
        assert_eq!(
            (
                rep.rows_processed,
                rep.rows_failed,
                rep.rows_no_legal,
                rep.trace_count
            ),
            (
                local_rep.rows_processed,
                local_rep.rows_failed,
                local_rep.rows_no_legal,
                local_rep.trace_count
            )
        );
        for (a, b) in remote.iter().zip(&local) {
            assert_eq!(
                (a.verb_id, a.action_id, a.target_id, a.waypoint_id),
                (b.verb_id, b.action_id, b.target_id, b.waypoint_id)
            );
            assert_eq!(
                a.score.to_bits(),
                b.score.to_bits(),
                "same CPU code, same bits"
            );
        }
        assert_eq!(&traces[..n], &local_tr[..]);
        // The echoed version drives the stale check on the game side.
        let mut live = vec![prev; ROWS];
        assert!(apply_decisions(&rep, sv + 1, &remote, &mut live).is_err());
        assert_eq!(live, vec![prev; ROWS]);
        apply_decisions(&rep, sv, &remote, &mut live).unwrap();
        assert_eq!(live, remote);
    };
    check(&mut r, 77);

    // Wrong lengths are refused locally.
    let mut d = vec![prev; ROWS - 1];
    assert!(matches!(
        r.think(rb, 1, &raw, &cands, &mut d, &mut []),
        Err(RemoteError::Shape(_))
    ));

    // While a GPU job holds the data region, THINK is refused.
    let (_case, plan) = long_job(&mut r);
    let t = r.submit(plan, &_case.inputs()).unwrap();
    let mut dd = vec![prev; ROWS];
    assert!(matches!(
        r.think(rb, 1, &raw, &cands, &mut dd, &mut []),
        Err(RemoteError::Busy)
    ));
    // The host refuses too (not only the client's own check).
    let mut m = [0u8; 16];
    m[..4].copy_from_slice(&rb.id().to_le_bytes());
    m[4..8].copy_from_slice(&1u32.to_le_bytes());
    if !r.poll(t).unwrap() {
        let raw_think = r.debug_raw_request(req::THINK, &m, 16);
        assert!(
            matches!(
                raw_think,
                Err(RemoteError::Host {
                    code: code::BUSY,
                    ..
                })
            ),
            "{raw_think:?}"
        );
    }
    let mut poll_ns = Vec::new();
    wait(&mut r, t, &mut poll_ns);
    let (mut y, mut p) = (vec![0.0; _case.mn], vec![0.0; _case.mn]);
    r.read(plan, t, &mut [&mut y, &mut p]).unwrap();

    // The brain survives a host crash + respawn.
    r.kill_host();
    let t0 = Instant::now();
    while r.check().is_ok() {
        assert!(t0.elapsed() < LOSS_BOUND, "host loss not detected");
        std::thread::sleep(Duration::from_millis(5));
    }
    r.respawn().unwrap();
    check(&mut r, 78);
    // Malformed thinker requests are answered with errors; the host lives on.
    let short = r.debug_raw_request(req::THINK, &[0u8; 3], 3);
    assert!(
        matches!(
            short,
            Err(RemoteError::Host {
                code: code::PROTOCOL,
                ..
            })
        ),
        "{short:?}"
    );
    let mut m = [0u8; 16];
    m[..4].copy_from_slice(&15u32.to_le_bytes());
    m[4..8].copy_from_slice(&1u32.to_le_bytes());
    let unknown = r.debug_raw_request(req::THINK, &m, 16);
    assert!(
        matches!(
            unknown,
            Err(RemoteError::Host {
                code: code::UNKNOWN_BRAIN,
                ..
            })
        ),
        "{unknown:?}"
    );
    m[..4].copy_from_slice(&rb.id().to_le_bytes());
    m[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    let too_many = r.debug_raw_request(req::THINK, &m, 16);
    assert!(
        matches!(
            too_many,
            Err(RemoteError::Host {
                code: code::CAPACITY,
                ..
            })
        ),
        "{too_many:?}"
    );
    let garbage: Vec<u8> = (0..200u32).map(|i| (i * 31 % 251) as u8).collect();
    assert!(r.debug_raw_request(req::LOAD_BRAIN, &garbage, 200).is_err());
    let mut lb = Vec::new();
    uae_remote::proto::LoadBrainMsg {
        brain_id: 2,
        max_batch: 4,
        max_trace: 0,
        brain_text: "weights = [ 1.0 ]".into(),
        adapter_text: None,
    }
    .encode(&mut lb);
    let blob = r.debug_raw_request(req::LOAD_BRAIN, &lb, lb.len() as u32);
    assert!(
        matches!(&blob, Err(RemoteError::Host { message, .. }) if message.contains("unlabeled weight matrix")),
        "{blob:?}"
    );
    r.check().unwrap();
    check(&mut r, 79);

    r.unload_brain(rb).unwrap();
    let mut dd = vec![prev; ROWS];
    assert!(r.think(rb, 1, &raw, &cands, &mut dd, &mut []).is_err());
}
