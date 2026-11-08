#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| ekit_fuzz::shares_text(data));
