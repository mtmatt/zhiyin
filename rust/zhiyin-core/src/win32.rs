//! What mapping a file takes of Windows.

use std::ffi::c_void;

pub type Handle = *mut c_void;
pub const PAGE_READONLY: u32 = 0x02;
pub const FILE_MAP_READ: u32 = 0x0004;

extern "system" {
    pub fn CreateFileMappingW(
        hFile: Handle,
        lpFileMappingAttributes: *const c_void,
        flProtect: u32,
        dwMaximumSizeHigh: u32,
        dwMaximumSizeLow: u32,
        lpName: *const u16,
    ) -> Handle;

    pub fn MapViewOfFile(
        hFileMappingObject: Handle,
        dwDesiredAccess: u32,
        dwFileOffsetHigh: u32,
        dwFileOffsetLow: u32,
        dwNumberOfBytesToMap: usize,
    ) -> *mut c_void;

    pub fn UnmapViewOfFile(lpBaseAddress: *const c_void) -> i32;
    pub fn CloseHandle(hObject: Handle) -> i32;
}
