//! `zai-host`: helper process owning the GPU engine for `zephyr-ai-remote`
//! clients. Started by the client as `zai-host --shm <path>`.

fn main() {
    std::process::exit(zephyr_ai_remote::host::host_main());
}
