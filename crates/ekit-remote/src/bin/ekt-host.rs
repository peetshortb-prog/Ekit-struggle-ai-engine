//! `ekt-host`: helper process owning the GPU engine for `ekit-remote`
//! clients. Started by the client as `ekt-host --shm <path>`.

fn main() {
    std::process::exit(ekit_remote::host::host_main());
}
