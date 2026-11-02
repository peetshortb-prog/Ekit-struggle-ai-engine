//! `vdk-host`: helper process owning the GPU engine for `verdikt-remote`
//! clients. Started by the client as `vdk-host --shm <path>`.

fn main() {
    std::process::exit(verdikt_remote::host::host_main());
}
