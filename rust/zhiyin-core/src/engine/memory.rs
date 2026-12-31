//! Giving freed memory back to the system.

/// Have the allocator give back the pages it holds but does not use: until then they
/// count towards the process's footprint, which an iOS keyboard is ended for. Does
/// nothing on other systems, which have no such limit.
pub(super) fn return_freed_pages() {
    #[cfg(target_vendor = "apple")]
    {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: usize) -> usize;
        }
        // SAFETY: of `malloc/malloc.h`; NULL and 0 stand for every zone and as much as
        // it can, and what is in use stays.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
}
