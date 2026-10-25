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
            "panic" => assert!(matches!(why, LostReason::Exited(_))),
            // SIGABRT may write a core dump first (e.g. apport/systemd-coredump
            // on CI runners); the process then stays alive past the 500 ms
            // heartbeat window. Either path is a correct loss detection.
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
