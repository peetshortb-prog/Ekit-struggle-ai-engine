#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| ekit_fuzz::brain_binary(data));
