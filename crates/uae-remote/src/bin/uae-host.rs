//! `uae-host`: helper process owning the GPU engine for `uae-remote`
//! clients. Started by the client as `uae-host --shm <path>`.

fn main() {
    std::process::exit(uae_remote::host::host_main());
}
