//! The AK3 device memory layer of field_k3 builds (`gpu1to1::ak3_mem`):
//! upload, write, download and drop order, and its byte counter.
#![cfg(all(feature = "cuda_kernels", feature = "field_k3"))]

use zkml_proto::gpu1to1::ak3_mem::{live_bytes, peak_bytes, Class, DevBuf, Stream};

#[test]
fn ak3_mem_round_trips_and_counts_bytes() {
    let s = Stream::compute();
    assert!(!s.is_main(), "AK3 needs the non-blocking compute stream");
    let live0 = live_bytes();
    let host: Vec<u64> = (0..4099u64).map(|x| x.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
    let a = DevBuf::upload_on(&host, Class::Work, s).expect("upload");
    assert_eq!(a.download_on(s).expect("download"), host);
    let z = DevBuf::<u64>::zeroed_on(1000, Class::Work, s).expect("zeroed");
    assert_eq!(z.download_on(s).expect("download"), vec![0u64; 1000]);
    let back: Vec<u64> = host.iter().rev().copied().collect();
    a.write_on(&back, s).expect("write");
    assert!(a.write_on(&back[1..], s).is_err(), "length checked");
    assert_eq!(a.download_on(s).expect("download"), back);
    assert_eq!(live_bytes(), live0 + 8 * (4099 + 1000));
    assert!(peak_bytes() >= live0 + 8 * (4099 + 1000));
    drop(z);
    drop(a);
    assert_eq!(live_bytes(), live0, "drop returns every byte");
    let e = DevBuf::<u32>::zeroed_on(0, Class::Work, s).expect("empty");
    assert!(e.is_empty() && e.download_on(s).expect("download").is_empty());
    println!("AK3_MEM_TEST_PASS");
}
