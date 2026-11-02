#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| ekit_fuzz::remote_proto(data));
