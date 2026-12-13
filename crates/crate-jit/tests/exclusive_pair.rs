// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The pair forms of the exclusive accesses.
//!
//! The second register of an LDXP/LDAXP or STXP/STLXP pair may be XZR: `stxp
//! w10, x9, xzr, [x8]`, which the Swift concurrency runtime uses to clear a
//! task's status, stores a *zero* to the second word. The access still covers
//! its 16 bytes, so `rt2 != 31` cannot stand in for "not a pair" -- reading it
//! that way writes the first word and leaves the second alone, which is how a
//! task's status record kept a freed dictionary's bytes and the runtime later
//! followed them as a pointer.
//!
//! These tests run the instructions translated only (no native oracle, so they
//! build on any host) and check both the memory and the status register.

#![cfg(target_arch = "aarch64")]

use std::sync::Arc;

use crate_core::memory::{GuestMemory, RamBlock};
use crate_jit::backend::{CodeCache, Cpu, Stop};

/// A page-aligned, readable/writable/executable mapping used as the guest's
/// RAM: the code at the start, the pair's 32 bytes further up.
struct Shared {
    ptr: *mut u8,
    len: usize,
}

impl Shared {
    fn new(len: usize) -> Self {
        // SAFETY: a fresh shared anonymous mapping aliases nothing.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANON,
                -1,
                0,
            )
        };
        assert!(ptr != libc::MAP_FAILED, "mapping shared RWX memory");
        Shared {
            ptr: ptr.cast(),
            len,
        }
    }

    fn addr(&self) -> u64 {
        self.ptr as u64
    }

    fn write(&self, off: usize, bytes: &[u8]) {
        assert!(off + bytes.len() <= self.len);
        // SAFETY: `off + bytes.len()` is inside the mapping, checked above.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.add(off), bytes.len()) }
    }

    fn read(&self, off: usize, len: usize) -> Vec<u8> {
        assert!(off + len <= self.len);
        let mut v = vec![0u8; len];
        // SAFETY: as for `write`.
        unsafe { std::ptr::copy_nonoverlapping(self.ptr.add(off), v.as_mut_ptr(), len) }
        v
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: mapped in `new` with this length.
        unsafe { libc::munmap(self.ptr.cast(), self.len) };
    }
}

struct ExternalRam {
    ptr: *mut u8,
    len: usize,
}

// SAFETY: the mapping outlives every use here and one test thread drives it.
unsafe impl Send for ExternalRam {}
// SAFETY: as for Send.
unsafe impl Sync for ExternalRam {}

// SAFETY: the pointer and length are the mapping's, valid for its lifetime.
unsafe impl RamBlock for ExternalRam {
    fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }
    fn len(&self) -> usize {
        self.len
    }
}

fn guest_memory(shared: &Shared) -> Arc<GuestMemory> {
    let block: Arc<dyn RamBlock> = Arc::new(ExternalRam {
        ptr: shared.ptr,
        len: shared.len,
    });
    Arc::new(GuestMemory::new(vec![(shared.addr(), block)]).unwrap())
}

const RAM_SIZE: usize = 1 << 16;
const CODE_OFF: usize = 0x100;
const DATA_OFF: usize = 0x2000;

/// Runs `form`, then a BRK, and returns the CPU and the 32 bytes at the pair.
fn run(shared: &Shared, form: &[u32], fast: bool) -> (Box<Cpu>, Vec<u8>) {
    let words: Vec<u32> = form.iter().copied().chain([0xd420_0000]).collect();
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    shared.write(0, &[0u8; 0x1000]);
    shared.write(CODE_OFF, &code);
    let mut cache = CodeCache::with_mode(4 << 20, fast).unwrap();
    let mut cpu = Cpu::new(guest_memory(shared));
    cpu.state.x[1] = shared.addr() + DATA_OFF as u64;
    cpu.state.x[7] = FIRST;
    cpu.state.x[8] = SECOND;
    cpu.state.pc = shared.addr() + CODE_OFF as u64;
    let stop = cpu.run(&mut cache);
    assert_eq!(stop, Stop::Brk(0), "form {form:08x?}, fast {fast}");
    (cpu, shared.read(DATA_OFF, 32))
}

const FIRST: u64 = 0xa1a1_b2b2_c3c3_d4d4;
const SECOND: u64 = 0x0e0e_1f1f_2e2e_3d3d;

fn word(data: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(data[off..off + 8].try_into().unwrap())
}

#[test]
fn a_store_exclusive_pair_with_xzr_stores_the_second_word() {
    let shared = Shared::new(RAM_SIZE);
    // ldxp x4, x5, [x1] ; stxp w6, x7, xzr, [x1]
    const WITH_XZR: [u32; 2] = [0xc87f_1424, 0xc826_7c27];
    for fast in [true, false] {
        shared.write(DATA_OFF, &[0xffu8; 32]);
        let (cpu, data) = run(&shared, &WITH_XZR, fast);
        assert_eq!(cpu.state.x[6], 0, "the store must succeed (fast {fast})");
        assert_eq!(word(&data, 0), FIRST, "the first word (fast {fast})");
        assert_eq!(
            word(&data, 8),
            0,
            "the second word is the XZR the pair stores (fast {fast})"
        );
    }
}

#[test]
fn a_store_exclusive_pair_with_two_registers_stores_both() {
    let shared = Shared::new(RAM_SIZE);
    // ldxp x4, x5, [x1] ; stxp w6, x7, x8, [x1]
    const WITH_A_PAIR: [u32; 2] = [0xc87f_1424, 0xc826_2027];
    for fast in [true, false] {
        shared.write(DATA_OFF, &[0xffu8; 32]);
        let (cpu, data) = run(&shared, &WITH_A_PAIR, fast);
        assert_eq!(cpu.state.x[6], 0, "the store must succeed (fast {fast})");
        assert_eq!(word(&data, 0), FIRST, "the first word (fast {fast})");
        assert_eq!(word(&data, 8), SECOND, "the second word (fast {fast})");
    }
}

#[test]
fn a_store_exclusive_pair_for_another_address_fails() {
    let shared = Shared::new(RAM_SIZE);
    // ldxp x4, x5, [x1] ; add x1, x1, #0x10 ; stxp w6, x7, xzr, [x1]
    const ELSEWHERE: [u32; 3] = [0xc87f_1424, 0x9100_4021, 0xc826_7c27];
    for fast in [true, false] {
        shared.write(DATA_OFF, &[0xffu8; 32]);
        let (cpu, data) = run(&shared, &ELSEWHERE, fast);
        assert_eq!(cpu.state.x[6], 1, "the store must fail (fast {fast})");
        assert_eq!(
            word(&data, 0),
            u64::MAX,
            "a failed pair leaves the words alone (fast {fast})"
        );
        assert_eq!(word(&data, 8), u64::MAX, "and the second (fast {fast})");
    }
}
