//! Files and directories on UTF-8 `&str` paths, straight over the OS calls (`open` / `pread` on Linux,
//! `CreateFileW` / `ReadFile` on Windows). Reads are positioned (`read_at`), so a [`File`] is shared by `&`
//! across threads with no cursor.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

/// An OS error code (`errno` / `GetLastError`) or one of the crate's own ([`Error::UNEXPECTED_EOF`],
/// [`Error::INVALID_UTF8`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Error(i32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ErrorKind {
    NotFound,
    AlreadyExists,
    Other,
}

pub type Result<T> = core::result::Result<T, Error>;

impl Error {
    pub const UNEXPECTED_EOF: Error = Error(-1);
    pub const INVALID_UTF8: Error = Error(-2);

    pub fn code(&self) -> i32 {
        self.0
    }

    pub fn kind(&self) -> ErrorKind {
        sys::kind(self.0)
    }

    fn last() -> Error {
        Error(sys::last_error())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            -1 => f.write_str("unexpected end of file"),
            -2 => f.write_str("invalid UTF-8"),
            c => write!(f, "os error {c}"),
        }
    }
}

impl core::error::Error for Error {}

/// One directory entry (never `.` or `..`).
pub struct DirEntry {
    pub name: String,
    /// Whether the entry is a directory, resolving a symlink to its target.
    pub is_dir: bool,
    /// Whether the entry itself is a symlink (never traversed by `remove_dir_all`).
    pub is_link: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Metadata {
    pub len: u64,
    pub is_dir: bool,
    /// Last modification, nanoseconds since the Unix epoch (0 before it).
    pub modified: u64,
}

pub struct File(sys::Raw);

// SAFETY: a file descriptor / handle; positioned reads on it are thread-safe.
unsafe impl Send for File {}
// SAFETY: as above.
unsafe impl Sync for File {}

impl File {
    pub fn open(path: &str) -> Result<File> {
        sys::open(path, false)
    }

    /// Creates `path` for writing, truncating an existing file.
    pub fn create(path: &str) -> Result<File> {
        sys::open(path, true)
    }

    pub fn len(&self) -> Result<u64> {
        sys::len(&self.0)
    }

    pub fn is_empty(&self) -> Result<bool> {
        self.len().map(|n| n == 0)
    }

    /// Reads up to `buf.len()` bytes at `offset`; 0 at or past the end.
    pub fn read_at(&self, buf: &mut [u8], offset: u64) -> Result<usize> {
        // SAFETY: a slice is a valid writable region.
        unsafe { sys::read_at(&self.0, buf.as_mut_ptr(), buf.len(), offset) }
    }

    /// Fills `buf` from `offset`, or fails with [`Error::UNEXPECTED_EOF`].
    pub fn read_exact_at(&self, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
        while !buf.is_empty() {
            match self.read_at(buf, offset)? {
                0 => return Err(Error::UNEXPECTED_EOF),
                n => {
                    buf = &mut buf[n..];
                    offset += n as u64;
                }
            }
        }
        Ok(())
    }

    /// Appends all of `data` at the file's cursor.
    pub fn write_all(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let n = sys::write(&self.0, data)?;
            data = &data[n..];
        }
        Ok(())
    }
}

impl Drop for File {
    fn drop(&mut self) {
        sys::close(&self.0);
    }
}

pub fn read(path: &str) -> Result<Vec<u8>> {
    let f = File::open(path)?;
    // `len` is 0 for pseudo files; read to the end either way.
    let mut v: Vec<u8> = Vec::with_capacity((f.len().unwrap_or(0) as usize).max(4096) + 1);
    loop {
        if v.len() == v.capacity() {
            v.reserve(v.capacity());
        }
        let spare = v.capacity() - v.len();
        // SAFETY: the spare capacity is a valid writable region; `n` bytes of it are initialised by the read.
        let n = unsafe { sys::read_at(&f.0, v.as_mut_ptr().add(v.len()), spare, v.len() as u64)? };
        if n == 0 {
            return Ok(v);
        }
        // SAFETY: the OS initialised `n` bytes past the old length.
        unsafe { v.set_len(v.len() + n) };
    }
}

pub fn read_to_string(path: &str) -> Result<String> {
    String::from_utf8(read(path)?).map_err(|_utf8| Error::INVALID_UTF8)
}

pub fn write(path: &str, data: &[u8]) -> Result<()> {
    File::create(path)?.write_all(data)
}

/// Renames `from` to `to`, replacing an existing target.
pub fn rename(from: &str, to: &str) -> Result<()> {
    sys::rename(from, to)
}

pub fn create_dir(path: &str) -> Result<()> {
    sys::create_dir(path)
}

/// Creates `path` and every missing parent; an existing directory is fine.
pub fn create_dir_all(path: &str) -> Result<()> {
    match create_dir(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            match crate::path::parent(path) {
                Some(p) if !p.is_empty() => create_dir_all(p)?,
                _ => return Err(e),
            }
            create_dir(path).or_else(|e| if is_dir(path) { Ok(()) } else { Err(e) })
        }
        Err(e) => {
            if is_dir(path) {
                Ok(())
            } else {
                Err(e)
            }
        }
    }
}

pub fn remove_file(path: &str) -> Result<()> {
    sys::remove_file(path)
}

/// Removes `path` and everything under it.
pub fn remove_dir_all(path: &str) -> Result<()> {
    for e in read_dir(path)? {
        let child = crate::path::join(path, &e.name);
        if e.is_dir && !e.is_link {
            remove_dir_all(&child)?
        } else {
            remove_file(&child)?
        }
    }
    sys::remove_dir(path)
}

/// The entries of the directory `path`, in no particular order.
pub fn read_dir(path: &str) -> Result<Vec<DirEntry>> {
    sys::read_dir(path)
}

pub fn metadata(path: &str) -> Result<Metadata> {
    sys::metadata(path)
}

pub fn exists(path: &str) -> bool {
    metadata(path).is_ok()
}

pub fn is_file(path: &str) -> bool {
    metadata(path).is_ok_and(|m| !m.is_dir)
}

pub fn is_dir(path: &str) -> bool {
    metadata(path).is_ok_and(|m| m.is_dir)
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use core::ffi::CStr;

    pub type Raw = libc::c_int;

    pub fn last_error() -> i32 {
        // SAFETY: errno is thread-local and always readable.
        unsafe { *libc::__errno_location() }
    }

    pub fn kind(code: i32) -> ErrorKind {
        match code {
            libc::ENOENT => ErrorKind::NotFound,
            libc::EEXIST => ErrorKind::AlreadyExists,
            _ => ErrorKind::Other,
        }
    }

    /// Runs `f` on `path` as a NUL-terminated string (a stack buffer unless the path is long).
    pub fn with_cstr<R>(path: &str, f: impl FnOnce(*const libc::c_char) -> R) -> Result<R> {
        let b = path.as_bytes();
        if b.contains(&0) {
            return Err(Error(libc::EINVAL));
        }
        if b.len() < 512 {
            let mut buf = [0u8; 512];
            buf[..b.len()].copy_from_slice(b);
            Ok(f(buf.as_ptr().cast()))
        } else {
            let mut v = Vec::with_capacity(b.len() + 1);
            v.extend_from_slice(b);
            v.push(0);
            Ok(f(v.as_ptr().cast()))
        }
    }

    fn check(r: libc::c_int) -> Result<()> {
        if r < 0 { Err(Error::last()) } else { Ok(()) }
    }

    pub fn open(path: &str, write: bool) -> Result<File> {
        let flags = if write {
            libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC
        } else {
            libc::O_RDONLY
        } | libc::O_CLOEXEC;
        // SAFETY: NUL-terminated path.
        let fd = with_cstr(path, |p| unsafe {
            libc::open(p, flags, 0o666 as libc::c_uint)
        })?;
        if fd < 0 {
            Err(Error::last())
        } else {
            Ok(File(fd))
        }
    }

    pub fn close(fd: &Raw) {
        // SAFETY: a descriptor this crate opened, closed once.
        unsafe { libc::close(*fd) };
    }

    pub fn len(fd: &Raw) -> Result<u64> {
        let mut st = core::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: valid out pointer.
        check(unsafe { libc::fstat(*fd, st.as_mut_ptr()) })?;
        // SAFETY: fstat succeeded.
        Ok(unsafe { st.assume_init() }.st_size as u64)
    }

    /// # Safety
    /// `buf` is writable for `len` bytes.
    pub unsafe fn read_at(fd: &Raw, buf: *mut u8, len: usize, offset: u64) -> Result<usize> {
        loop {
            // SAFETY: by the contract above.
            let n = unsafe { libc::pread(*fd, buf.cast(), len, offset as libc::off_t) };
            if n >= 0 {
                return Ok(n as usize);
            }
            let e = Error::last();
            if e.0 != libc::EINTR {
                return Err(e);
            }
        }
    }

    pub fn write(fd: &Raw, data: &[u8]) -> Result<usize> {
        loop {
            // SAFETY: a slice is a valid readable region.
            let n = unsafe { libc::write(*fd, data.as_ptr().cast(), data.len()) };
            if n >= 0 {
                return Ok(n as usize);
            }
            let e = Error::last();
            if e.0 != libc::EINTR {
                return Err(e);
            }
        }
    }

    pub fn rename(from: &str, to: &str) -> Result<()> {
        check(with_cstr(from, |f| {
            with_cstr(to, |t| unsafe { libc::rename(f, t) })
        })??)
    }

    pub fn create_dir(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(with_cstr(path, |p| unsafe { libc::mkdir(p, 0o777) })?)
    }

    pub fn remove_file(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(with_cstr(path, |p| unsafe { libc::unlink(p) })?)
    }

    pub fn remove_dir(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(with_cstr(path, |p| unsafe { libc::rmdir(p) })?)
    }

    fn stat_of(p: *const libc::c_char) -> Result<libc::stat> {
        let mut st = core::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: NUL-terminated path, valid out pointer.
        check(unsafe { libc::stat(p, st.as_mut_ptr()) })?;
        // SAFETY: stat succeeded.
        Ok(unsafe { st.assume_init() })
    }

    pub fn metadata(path: &str) -> Result<Metadata> {
        let st = with_cstr(path, stat_of)??;
        let modified = (st.st_mtime.max(0) as u64) * 1_000_000_000 + st.st_mtime_nsec as u64;
        Ok(Metadata {
            len: st.st_size as u64,
            is_dir: st.st_mode & libc::S_IFMT == libc::S_IFDIR,
            modified,
        })
    }

    pub fn read_dir(path: &str) -> Result<Vec<DirEntry>> {
        // SAFETY: NUL-terminated path.
        let dir = with_cstr(path, |p| unsafe { libc::opendir(p) })?;
        if dir.is_null() {
            return Err(Error::last());
        }
        let mut out = Vec::new();
        loop {
            // SAFETY: `dir` is open; the entry is read before the next call.
            let ent = unsafe { libc::readdir(dir) };
            if ent.is_null() {
                break;
            }
            // SAFETY: readdir returned a valid entry whose name is NUL-terminated.
            let (name, ty) = unsafe { (CStr::from_ptr((*ent).d_name.as_ptr()), (*ent).d_type) };
            let name = name.to_bytes();
            if name == b"." || name == b".." {
                continue;
            }
            let name = String::from_utf8_lossy(name).into_owned();
            let full = crate::path::join(path, &name);
            let (is_link, is_dir) = match ty {
                libc::DT_DIR => (false, true),
                libc::DT_REG => (false, false),
                // Symlinks: a directory only through the link's target.
                libc::DT_LNK => (true, metadata(&full).is_ok_and(|m| m.is_dir)),
                // Filesystems without d_type: ask without following, then through the link.
                _ => {
                    // SAFETY: zeroed `stat` is a valid out buffer; NUL-terminated path.
                    let mut st: libc::stat = unsafe { core::mem::zeroed() };
                    let ok = with_cstr(&full, |p| unsafe { libc::lstat(p, &mut st) })
                        .is_ok_and(|r| r == 0);
                    let link = ok && st.st_mode & libc::S_IFMT == libc::S_IFLNK;
                    let dir = if link {
                        metadata(&full).is_ok_and(|m| m.is_dir)
                    } else {
                        ok && st.st_mode & libc::S_IFMT == libc::S_IFDIR
                    };
                    (link, dir)
                }
            };
            out.push(DirEntry {
                name,
                is_dir,
                is_link,
            });
        }
        // SAFETY: `dir` is open, closed once.
        unsafe { libc::closedir(dir) };
        Ok(out)
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;
    use core::ptr::{null, null_mut};

    pub struct Raw(HANDLE);

    fn invalid(h: HANDLE) -> bool {
        h as isize == -1
    }

    pub fn last_error() -> i32 {
        // SAFETY: plain Win32 call.
        unsafe { GetLastError() as i32 }
    }

    pub fn kind(code: i32) -> ErrorKind {
        match code {
            2 | 3 => ErrorKind::NotFound,
            80 | 183 => ErrorKind::AlreadyExists,
            _ => ErrorKind::Other,
        }
    }

    pub fn wide(path: &str) -> Vec<u16> {
        path.encode_utf16().chain(core::iter::once(0)).collect()
    }

    fn check(ok: BOOL) -> Result<()> {
        if ok == 0 { Err(Error::last()) } else { Ok(()) }
    }

    pub fn open(path: &str, write: bool) -> Result<File> {
        let (access, disp) = if write {
            (GENERIC_WRITE, CREATE_ALWAYS)
        } else {
            (GENERIC_READ, OPEN_EXISTING)
        };
        let w = wide(path);
        // SAFETY: NUL-terminated path.
        let h = unsafe {
            CreateFileW(
                w.as_ptr(),
                access,
                FILE_SHARE_ALL,
                null(),
                disp,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            )
        };
        if invalid(h) {
            Err(Error::last())
        } else {
            Ok(File(Raw(h)))
        }
    }

    pub fn close(f: &Raw) {
        // SAFETY: a handle this crate opened, closed once.
        unsafe { CloseHandle(f.0) };
    }

    pub fn len(f: &Raw) -> Result<u64> {
        let mut n = 0i64;
        // SAFETY: valid out pointer.
        check(unsafe { GetFileSizeEx(f.0, &mut n) })?;
        Ok(n as u64)
    }

    /// # Safety
    /// `buf` is writable for `len` bytes.
    pub unsafe fn read_at(f: &Raw, buf: *mut u8, len: usize, offset: u64) -> Result<usize> {
        let mut ov = OVERLAPPED {
            internal: 0,
            internal_high: 0,
            offset: offset as DWORD,
            offset_high: (offset >> 32) as DWORD,
            event: null_mut(),
        };
        let mut n: DWORD = 0;
        // SAFETY: by the contract above; the handle is synchronous, so the read completes before returning.
        let ok = unsafe { ReadFile(f.0, buf.cast(), len.min(1 << 30) as DWORD, &mut n, &mut ov) };
        if ok == 0 {
            let e = last_error();
            return if e as DWORD == ERROR_HANDLE_EOF {
                Ok(0)
            } else {
                Err(Error(e))
            };
        }
        Ok(n as usize)
    }

    pub fn write(f: &Raw, data: &[u8]) -> Result<usize> {
        let mut n: DWORD = 0;
        // SAFETY: a slice is a valid readable region.
        check(unsafe {
            WriteFile(
                f.0,
                data.as_ptr().cast(),
                data.len().min(1 << 30) as DWORD,
                &mut n,
                null_mut(),
            )
        })?;
        Ok(n as usize)
    }

    pub fn rename(from: &str, to: &str) -> Result<()> {
        let (f, t) = (wide(from), wide(to));
        // SAFETY: NUL-terminated paths.
        check(unsafe { MoveFileExW(f.as_ptr(), t.as_ptr(), MOVEFILE_REPLACE_EXISTING) })
    }

    pub fn create_dir(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(unsafe { CreateDirectoryW(wide(path).as_ptr(), null()) })
    }

    pub fn remove_file(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(unsafe { DeleteFileW(wide(path).as_ptr()) })
    }

    pub fn remove_dir(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        check(unsafe { RemoveDirectoryW(wide(path).as_ptr()) })
    }

    pub fn metadata(path: &str) -> Result<Metadata> {
        let mut d = core::mem::MaybeUninit::<WIN32_FILE_ATTRIBUTE_DATA>::uninit();
        // SAFETY: NUL-terminated path, valid out pointer.
        check(unsafe {
            GetFileAttributesExW(
                wide(path).as_ptr(),
                GET_FILE_EX_INFO_STANDARD,
                d.as_mut_ptr(),
            )
        })?;
        // SAFETY: the call succeeded.
        let d = unsafe { d.assume_init() };
        Ok(Metadata {
            len: (u64::from(d.size_high) << 32) | u64::from(d.size_low),
            is_dir: d.attributes & FILE_ATTRIBUTE_DIRECTORY != 0,
            modified: d.write.ticks().saturating_sub(FILETIME_UNIX_EPOCH) * 100,
        })
    }

    pub fn read_dir(path: &str) -> Result<Vec<DirEntry>> {
        let pattern = wide(&crate::path::join(path, "*"));
        let mut data = core::mem::MaybeUninit::<WIN32_FIND_DATAW>::uninit();
        // SAFETY: NUL-terminated pattern, valid out pointer.
        let h = unsafe {
            FindFirstFileExW(
                pattern.as_ptr(),
                FIND_EX_INFO_BASIC,
                data.as_mut_ptr(),
                FIND_EX_SEARCH_NAME_MATCH,
                null(),
                FIND_FIRST_EX_LARGE_FETCH,
            )
        };
        if invalid(h) {
            return Err(Error::last());
        }
        let mut out = Vec::new();
        loop {
            // SAFETY: the last find call filled `data`.
            let d = unsafe { &*data.as_ptr() };
            let len = d
                .file_name
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(d.file_name.len());
            let name = String::from_utf16_lossy(&d.file_name[..len]);
            if name != "." && name != ".." {
                out.push(DirEntry {
                    name,
                    is_dir: d.attributes & FILE_ATTRIBUTE_DIRECTORY != 0,
                    is_link: false,
                });
            }
            // SAFETY: `h` is a live find handle, valid out pointer.
            if unsafe { FindNextFileW(h, data.as_mut_ptr()) } == 0 {
                break;
            }
        }
        let end = last_error();
        // SAFETY: `h` is a live find handle, closed once.
        unsafe { FindClose(h) };
        if end as DWORD == ERROR_NO_MORE_FILES {
            Ok(out)
        } else {
            Err(Error(end))
        }
    }
}
