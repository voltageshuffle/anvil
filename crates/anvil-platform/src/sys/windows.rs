//! Win32 declarations this crate calls (kernel32 and the synchronization import library).
#![allow(
    non_snake_case,
    clippy::upper_case_acronyms,
    reason = "Win32 names as documented"
)]

use core::ffi::c_void;

pub type HANDLE = *mut c_void;
pub type BOOL = i32;
pub type DWORD = u32;

pub const INFINITE: DWORD = 0xFFFF_FFFF;
pub const WAIT_OBJECT_0: DWORD = 0;
pub const FLS_OUT_OF_INDEXES: DWORD = 0xFFFF_FFFF;
pub const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;
pub const STACK_SIZE_PARAM_IS_A_RESERVATION: DWORD = 0x0001_0000;
pub const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: DWORD = 0x0000_0002;
pub const TIMER_ALL_ACCESS: DWORD = 0x001F_0003;

pub const GENERIC_READ: DWORD = 0x8000_0000;
pub const GENERIC_WRITE: DWORD = 0x4000_0000;
pub const FILE_SHARE_ALL: DWORD = 0x7;
pub const CREATE_ALWAYS: DWORD = 2;
pub const OPEN_EXISTING: DWORD = 3;
pub const FILE_ATTRIBUTE_NORMAL: DWORD = 0x80;
pub const FILE_ATTRIBUTE_DIRECTORY: DWORD = 0x10;
pub const MOVEFILE_REPLACE_EXISTING: DWORD = 1;
pub const FIND_EX_INFO_BASIC: i32 = 1;
pub const FIND_EX_SEARCH_NAME_MATCH: i32 = 0;
pub const FIND_FIRST_EX_LARGE_FETCH: DWORD = 2;
pub const GET_FILE_EX_INFO_STANDARD: i32 = 0;
pub const STD_ERROR_HANDLE: DWORD = 0xFFFF_FFF4;
pub const ERROR_HANDLE_EOF: DWORD = 38;
pub const ERROR_NO_MORE_FILES: DWORD = 18;
pub const ERROR_INVALID_NAME: DWORD = 123;
pub const ERROR_DIRECTORY: DWORD = 267;
pub const DELETE: DWORD = 0x10000;
pub const SYNCHRONIZE: DWORD = 0x100000;
pub const FILE_LIST_DIRECTORY: DWORD = 1;
pub const FILE_READ_ATTRIBUTES: DWORD = 0x80;
pub const FILE_SHARE_READ: DWORD = 1;
pub const FILE_SHARE_WRITE: DWORD = 2;
pub const FILE_FLAG_BACKUP_SEMANTICS: DWORD = 0x02000000;
pub const FILE_FLAG_OPEN_REPARSE_POINT: DWORD = 0x00200000;
pub const FILE_ATTRIBUTE_REPARSE_POINT: DWORD = 0x400;
pub const FILE_OPEN_REPARSE_POINT: DWORD = 0x00200000;
pub const FILE_OPEN_FOR_BACKUP_INTENT: DWORD = 0x4000;
pub const FILE_SYNCHRONOUS_IO_NONALERT: DWORD = 0x20;
pub const FILE_DISPOSITION_INFO: i32 = 4;
pub const FILE_ATTRIBUTE_TAG_INFO: i32 = 9;
pub const FILE_FULL_DIRECTORY_RESTART_INFO: i32 = 15;

#[repr(C)]
pub struct FileAttributeTagInfo {
    pub attributes: u32,
    pub tag: u32,
}

#[repr(C)]
pub struct FileDispositionInfo {
    pub delete_file: u8,
}

#[repr(C)]
pub struct FileFullDirInfo {
    pub next_entry_offset: u32,
    pub file_index: u32,
    pub creation_time: i64,
    pub last_access_time: i64,
    pub last_write_time: i64,
    pub change_time: i64,
    pub end_of_file: i64,
    pub allocation_size: i64,
    pub attributes: u32,
    pub file_name_length: u32,
    pub ea_size: u32,
    pub file_name: [u16; 1],
}

#[repr(C)]
pub struct UnicodeString {
    pub length: u16,
    pub maximum_length: u16,
    pub buffer: *const u16,
}

#[repr(C)]
pub struct ObjectAttributes {
    pub length: u32,
    pub root_directory: HANDLE,
    pub object_name: *const UnicodeString,
    pub attributes: u32,
    pub security_descriptor: *const c_void,
    pub security_quality_of_service: *const c_void,
}

#[repr(C)]
pub struct IoStatusBlock {
    pub status_or_pointer: usize,
    pub information: usize,
}

#[link(name = "pathcch")]
unsafe extern "system" {
    pub fn PathCchSkipRoot(path: *const u16, root_end: *mut *const u16) -> i32;
}

#[link(name = "ntdll")]
unsafe extern "system" {
    pub fn NtOpenFile(
        out: *mut HANDLE,
        access: u32,
        attrs: *const ObjectAttributes,
        io: *mut IoStatusBlock,
        share: u32,
        options: u32,
    ) -> i32;
    pub fn RtlNtStatusToDosError(status: i32) -> u32;
}

/// Seconds between 1601-01-01 and 1970-01-01, in 100 ns FILETIME ticks.
pub const FILETIME_UNIX_EPOCH: u64 = 116_444_736_000_000_000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FILETIME {
    pub low: DWORD,
    pub high: DWORD,
}

impl FILETIME {
    pub fn ticks(self) -> u64 {
        (u64::from(self.high) << 32) | u64::from(self.low)
    }
}

#[repr(C)]
pub struct OVERLAPPED {
    pub internal: usize,
    pub internal_high: usize,
    pub offset: DWORD,
    pub offset_high: DWORD,
    pub event: HANDLE,
}

#[repr(C)]
pub struct WIN32_FIND_DATAW {
    pub attributes: DWORD,
    pub creation: FILETIME,
    pub access: FILETIME,
    pub write: FILETIME,
    pub size_high: DWORD,
    pub size_low: DWORD,
    pub reserved0: DWORD,
    pub reserved1: DWORD,
    pub file_name: [u16; 260],
    pub alternate_file_name: [u16; 14],
}

#[repr(C)]
pub struct WIN32_FILE_ATTRIBUTE_DATA {
    pub attributes: DWORD,
    pub creation: FILETIME,
    pub access: FILETIME,
    pub write: FILETIME,
    pub size_high: DWORD,
    pub size_low: DWORD,
}

pub type ThreadStart = unsafe extern "system" fn(*mut c_void) -> DWORD;
pub type FlsCallback = unsafe extern "system" fn(*const c_void);
pub type CtrlHandler = unsafe extern "system" fn(DWORD) -> BOOL;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub fn QueryPerformanceCounter(count: *mut i64) -> BOOL;
    pub fn QueryPerformanceFrequency(freq: *mut i64) -> BOOL;
    pub fn CreateWaitableTimerExW(
        attrs: *const c_void,
        name: *const u16,
        flags: DWORD,
        access: DWORD,
    ) -> HANDLE;
    pub fn SetWaitableTimer(
        timer: HANDLE,
        due: *const i64,
        period: i32,
        completion: *const c_void,
        arg: *const c_void,
        resume: BOOL,
    ) -> BOOL;
    pub fn WaitForSingleObject(handle: HANDLE, ms: DWORD) -> DWORD;
    pub fn Sleep(ms: DWORD);
    pub fn CloseHandle(handle: HANDLE) -> BOOL;
    pub fn CreateThread(
        attrs: *const c_void,
        stack: usize,
        start: ThreadStart,
        arg: *mut c_void,
        flags: DWORD,
        id: *mut DWORD,
    ) -> HANDLE;
    pub fn SetThreadDescription(thread: HANDLE, name: *const u16) -> i32;
    pub fn GetActiveProcessorCount(group: u16) -> DWORD;
    pub fn GetCurrentThread() -> HANDLE;
    pub fn SetThreadPriority(thread: HANDLE, priority: i32) -> BOOL;
    pub fn SwitchToThread() -> BOOL;
    pub fn FlsAlloc(callback: Option<FlsCallback>) -> DWORD;
    pub fn FlsGetValue(index: DWORD) -> *mut c_void;
    pub fn FlsSetValue(index: DWORD, value: *const c_void) -> BOOL;
    pub fn LoadLibraryW(name: *const u16) -> *mut c_void;
    pub fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    pub fn FreeLibrary(module: *mut c_void) -> BOOL;
    pub fn SetConsoleCtrlHandler(handler: Option<CtrlHandler>, add: BOOL) -> BOOL;
    pub fn GetLastError() -> DWORD;
    pub fn CreateFileW(
        name: *const u16,
        access: DWORD,
        share: DWORD,
        attrs: *const c_void,
        disposition: DWORD,
        flags: DWORD,
        template: HANDLE,
    ) -> HANDLE;
    pub fn ReadFile(
        file: HANDLE,
        buf: *mut c_void,
        len: DWORD,
        read: *mut DWORD,
        overlapped: *mut OVERLAPPED,
    ) -> BOOL;
    pub fn WriteFile(
        file: HANDLE,
        buf: *const c_void,
        len: DWORD,
        written: *mut DWORD,
        overlapped: *mut OVERLAPPED,
    ) -> BOOL;
    pub fn GetFileSizeEx(file: HANDLE, size: *mut i64) -> BOOL;
    pub fn MoveFileExW(from: *const u16, to: *const u16, flags: DWORD) -> BOOL;
    pub fn CreateDirectoryW(name: *const u16, attrs: *const c_void) -> BOOL;
    pub fn DeleteFileW(name: *const u16) -> BOOL;
    pub fn GetFileInformationByHandleEx(
        file: HANDLE,
        class: i32,
        out: *mut c_void,
        size: DWORD,
    ) -> BOOL;
    pub fn SetFileInformationByHandle(
        file: HANDLE,
        class: i32,
        info: *const c_void,
        size: DWORD,
    ) -> BOOL;
    pub fn GetFullPathNameW(
        path: *const u16,
        size: DWORD,
        out: *mut u16,
        file_part: *mut *mut u16,
    ) -> DWORD;
    pub fn FindFirstFileExW(
        name: *const u16,
        info_level: i32,
        data: *mut WIN32_FIND_DATAW,
        search_op: i32,
        filter: *const c_void,
        flags: DWORD,
    ) -> HANDLE;
    pub fn FindNextFileW(find: HANDLE, data: *mut WIN32_FIND_DATAW) -> BOOL;
    pub fn FindClose(find: HANDLE) -> BOOL;
    pub fn GetFileAttributesExW(
        name: *const u16,
        level: i32,
        data: *mut WIN32_FILE_ATTRIBUTE_DATA,
    ) -> BOOL;
    pub fn GetEnvironmentVariableW(name: *const u16, buf: *mut u16, size: DWORD) -> DWORD;
    pub fn GetCommandLineW() -> *const u16;
    pub fn LocalFree(mem: *mut c_void) -> *mut c_void;
    pub fn GetModuleFileNameW(module: HANDLE, buf: *mut u16, size: DWORD) -> DWORD;
    pub fn GetCurrentDirectoryW(size: DWORD, buf: *mut u16) -> DWORD;
    pub fn ExitProcess(code: DWORD) -> !;
    pub fn TerminateProcess(process: HANDLE, code: DWORD) -> BOOL;
    pub fn GetCurrentProcess() -> HANDLE;
    pub fn GetStdHandle(which: DWORD) -> HANDLE;
    pub fn GetSystemTimePreciseAsFileTime(out: *mut FILETIME);
}

#[link(name = "shell32")]
unsafe extern "system" {
    pub fn CommandLineToArgvW(cmd: *const u16, argc: *mut i32) -> *mut *mut u16;
}

// The C runtime behind the allocator; `libc` links `msvcrt` for the rest.
#[link(name = "msvcrt")]
unsafe extern "C" {
    pub fn _aligned_malloc(size: usize, align: usize) -> *mut c_void;
    pub fn _aligned_free(ptr: *mut c_void);
}

#[link(name = "synchronization")]
unsafe extern "system" {
    pub fn WaitOnAddress(
        address: *const c_void,
        compare: *const c_void,
        size: usize,
        ms: DWORD,
    ) -> BOOL;
    pub fn WakeByAddressSingle(address: *const c_void);
}
