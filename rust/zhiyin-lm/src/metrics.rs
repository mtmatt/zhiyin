//! Native macOS memory footprint measurement (`task_info(TASK_VM_INFO)` + `proc_pid_rusage`).

#[derive(Debug, Clone, Copy, Default)]
pub struct MemorySnapshot {
    pub phys_footprint_bytes: u64,
    pub resident_size_bytes: u64,
    pub peak_phys_footprint_bytes: u64,
}

impl MemorySnapshot {
    pub fn phys_footprint_mib(&self) -> f64 {
        (self.phys_footprint_bytes as f64) / (1024.0 * 1024.0)
    }

    pub fn resident_size_mib(&self) -> f64 {
        (self.resident_size_bytes as f64) / (1024.0 * 1024.0)
    }

    pub fn peak_phys_footprint_mib(&self) -> f64 {
        (self.peak_phys_footprint_bytes as f64) / (1024.0 * 1024.0)
    }
}

#[cfg(target_os = "macos")]
pub fn current_memory_snapshot() -> MemorySnapshot {
    use std::mem::{size_of, zeroed};

    const TASK_VM_INFO: u32 = 22;
    const RUSAGE_INFO_V4: i32 = 4;

    // Layout matches `<mach/task_info.h>` `task_vm_info_data_t` on 64-bit macOS/iOS.
    #[repr(C)]
    struct TaskVmInfo {
        virtual_size: u64,
        region_count: i32,
        page_size: i32,
        resident_size: u64,
        resident_size_peak: u64,
        device: u64,
        device_peak: u64,
        internal: u64,
        internal_peak: u64,
        external: u64,
        external_peak: u64,
        reusable: u64,
        reusable_peak: u64,
        purgeable_volatile_pmap: u64,
        purgeable_volatile_resident: u64,
        purgeable_volatile_virtual: u64,
        compressed: u64,
        compressed_peak: u64,
        compressed_lifetime: u64,
        phys_footprint: u64,
        min_address: u64,
        max_address: u64,
        ledger_phys_footprint_peak: i64,
        ledger_purgeable_nonvolatile: i64,
        ledger_purgeable_novolatile_compressed: i64,
        ledger_purgeable_volatile: i64,
        ledger_purgeable_volatile_compressed: i64,
        ledger_tag_network_nonvolatile: i64,
        ledger_tag_network_nonvolatile_compressed: i64,
        ledger_tag_network_volatile: i64,
        ledger_tag_network_volatile_compressed: i64,
        ledger_tag_media_footprint: i64,
        ledger_tag_media_footprint_compressed: i64,
        ledger_tag_media_nofootprint: i64,
        ledger_tag_media_nofootprint_compressed: i64,
        ledger_tag_graphics_footprint: i64,
        ledger_tag_graphics_footprint_compressed: i64,
        ledger_tag_graphics_nofootprint: i64,
        ledger_tag_graphics_nofootprint_compressed: i64,
        ledger_tag_neural_footprint: i64,
        ledger_tag_neural_footprint_compressed: i64,
        ledger_tag_neural_nofootprint: i64,
        ledger_tag_neural_nofootprint_compressed: i64,
        limit_bytes_remaining: u64,
        decompressions: i32,
        ledger_swapins: i64,
        ledger_tag_neural_footprint_total: i64,
        ledger_tag_neural_footprint_total_peak: i64,
    }

    extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut libc::c_int,
            task_info_out_cnt: *mut u32,
        ) -> i32;
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut libc::c_void) -> i32;
    }

    let mut snap = MemorySnapshot::default();

    unsafe {
        let mut info: TaskVmInfo = zeroed();
        let mut count: u32 = (size_of::<TaskVmInfo>() / size_of::<u32>()) as u32;
        let kr = task_info(
            mach_task_self(),
            TASK_VM_INFO,
            (&mut info as *mut TaskVmInfo) as *mut libc::c_int,
            &mut count,
        );
        if kr == 0 {
            snap.phys_footprint_bytes = info.phys_footprint;
            snap.resident_size_bytes = info.resident_size;
            if info.ledger_phys_footprint_peak > 0 {
                snap.peak_phys_footprint_bytes = info.ledger_phys_footprint_peak as u64;
            }
        }

        let mut ri: libc::rusage_info_v4 = zeroed();
        if proc_pid_rusage(
            libc::getpid(),
            RUSAGE_INFO_V4,
            (&mut ri as *mut libc::rusage_info_v4) as *mut libc::c_void,
        ) == 0
        {
            if snap.phys_footprint_bytes == 0 {
                snap.phys_footprint_bytes = ri.ri_phys_footprint;
            }
            if ri.ri_lifetime_max_phys_footprint > snap.peak_phys_footprint_bytes {
                snap.peak_phys_footprint_bytes = ri.ri_lifetime_max_phys_footprint;
            }
        }
    }

    snap
}

#[cfg(not(target_os = "macos"))]
pub fn current_memory_snapshot() -> MemorySnapshot {
    MemorySnapshot::default()
}
