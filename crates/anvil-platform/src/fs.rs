//! Files and directories on UTF-8 `&str` paths, straight over the OS calls (`openat` / `pread64` / `getdents64`
//! system calls on Linux, `CreateFileW` / `ReadFile` on Windows). Reads are positioned (`read_at`), so a [`File`]
//! is shared by `&` across threads with no cursor.

use crate::fmt::{Fmt, Sink};
use crate::string::String;
use crate::vec::Vec;

/// An OS error code (`errno` / `GetLastError`) or one of the crate's own ([`Error::UNEXPECTED_EOF`],
/// [`Error::INVALID_UTF8`]).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Error(i32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    NotFound,
    AlreadyExists,
    Other,
}

pub type Result<T> = core::result::Result<T, Error>;

impl Error {
    pub const UNEXPECTED_EOF: Error = Error(-1);
    pub const INVALID_UTF8: Error = Error(-2);
    pub const WRITE_ZERO: Error = Error(-3);

    pub fn kind(&self) -> ErrorKind {
        sys::kind(self.0)
    }

    #[cfg(windows)]
    pub(crate) fn last() -> Error {
        Error(sys::last_error())
    }

    /// An OS error code (`errno` / `GetLastError` value) returned by a call that reports it directly.
    pub(crate) fn from_os(code: i32) -> Error {
        Error(code)
    }
}

impl Fmt for Error {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        match self.0 {
            -1 => out.put("unexpected end of file"),
            -2 => out.put("invalid UTF-8"),
            -3 => out.put("write made no progress"),
            c => crate::fmt!(out, "os error ", c),
        }
    }
}

impl crate::error::Cause for Error {}

/// One directory entry (never `.` or `..`).
pub struct DirEntry {
    pub name: String,
    /// Whether the entry is a directory, resolving a symlink to its target.
    pub is_dir: bool,
    /// Whether the entry is a symlink or a Windows reparse point.
    /// `remove_dir_all` removes these without traversing them.
    pub is_link: bool,
}

#[derive(Clone, Copy)]
pub struct Metadata {
    pub len: u64,
    pub is_dir: bool,
    /// Last modification, nanoseconds since the Unix epoch (0 before it).
    pub modified: u64,
}

pub struct File(sys::Raw);

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Read,
    Create,
}

// SAFETY: a file descriptor / handle; positioned reads on it are thread-safe.
unsafe impl Send for File {}
// SAFETY: as above.
unsafe impl Sync for File {}

impl File {
    pub fn open(path: &str) -> Result<File> {
        sys::open(path, Mode::Read)
    }

    /// Creates `path` for writing, truncating an existing file.
    pub fn create(path: &str) -> Result<File> {
        sys::open(path, Mode::Create)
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

    /// Writes all of `data` at the file's cursor.
    pub fn write_all(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let n = sys::write(&self.0, data)?;
            if n == 0 {
                return Err(Error::WRITE_ZERO);
            }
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

/// Copies the contents of `from` to `to` (created or truncated); returns the bytes copied.
pub fn copy(from: &str, to: &str) -> Result<u64> {
    let data = read(from)?;
    write(to, &data)?;
    Ok(data.len() as u64)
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

/// Removes `path` and everything under it without following links inside the tree.
pub fn remove_dir_all(path: &str) -> Result<()> {
    sys::remove_dir_all(path)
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

/// System calls (`sys::linux`); a failed call's `-errno` becomes the [`Error`] directly. Directories are read with
/// `getdents64` into one buffer per directory, names straight from the kernel's records.
#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use crate::sys::linux::*;
    use core::ffi::CStr;
    use core::mem::MaybeUninit;

    pub type Raw = i32;

    /// `getdents64` buffer per listed directory: a few hundred names per call.
    const DENTS: usize = 32 * 1024;

    pub fn kind(code: i32) -> ErrorKind {
        match code as isize {
            ENOENT => ErrorKind::NotFound,
            EEXIST => ErrorKind::AlreadyExists,
            _ => ErrorKind::Other,
        }
    }

    /// A system call result: the value, or the error its `-errno` names.
    #[inline]
    fn ret(r: isize) -> Result<usize> {
        if r < 0 {
            Err(Error(-r as i32))
        } else {
            Ok(r as usize)
        }
    }

    /// Runs `f` on `path` as a NUL-terminated string (a stack buffer unless the path is long).
    pub fn with_cstr<R>(path: &str, f: impl FnOnce(*const u8) -> R) -> Result<R> {
        let b = path.as_bytes();
        if b.contains(&0) {
            return Err(Error(EINVAL as i32));
        }
        if b.len() < 512 {
            let mut buf = MaybeUninit::<[u8; 512]>::uninit();
            let p = buf.as_mut_ptr().cast::<u8>();
            // SAFETY: `b.len() + 1 <= 512` bytes are written; `f` reads only up to the NUL.
            unsafe {
                core::ptr::copy_nonoverlapping(b.as_ptr(), p, b.len());
                p.add(b.len()).write(0);
            }
            Ok(f(p.cast_const()))
        } else {
            let mut v = Vec::with_capacity(b.len() + 1);
            v.extend_from_slice(b);
            v.push(0);
            Ok(f(v.as_ptr()))
        }
    }

    /// `openat(dir, path, flags | O_CLOEXEC)`; `path` is NUL-terminated.
    fn open_at(dir: usize, path: *const u8, flags: usize) -> Result<Raw> {
        // SAFETY: NUL-terminated path; 0o666 is the mode of a created file.
        ret(unsafe { syscall4(SYS_OPENAT, dir, path as usize, flags | O_CLOEXEC, 0o666) })
            .map(|fd| fd as Raw)
    }

    pub fn open(path: &str, mode: Mode) -> Result<File> {
        let flags = match mode {
            Mode::Read => O_RDONLY,
            Mode::Create => O_WRONLY | O_CREAT | O_TRUNC,
        };
        with_cstr(path, |p| open_at(AT_FDCWD, p, flags).map(File))?
    }

    pub fn close(fd: &Raw) {
        // SAFETY: a descriptor this crate opened, closed once.
        unsafe { syscall1(SYS_CLOSE, *fd as usize) };
    }

    pub fn len(fd: &Raw) -> Result<u64> {
        let mut st = MaybeUninit::<Stat>::uninit();
        // SAFETY: valid out pointer.
        ret(unsafe { syscall2(SYS_FSTAT, *fd as usize, st.as_mut_ptr() as usize) })?;
        // SAFETY: fstat succeeded, so it filled `st`.
        Ok(unsafe { st.assume_init() }.size as u64)
    }

    /// # Safety
    /// `buf` is writable for `len` bytes.
    pub unsafe fn read_at(fd: &Raw, buf: *mut u8, len: usize, offset: u64) -> Result<usize> {
        loop {
            // SAFETY: by the contract above.
            let n = unsafe {
                syscall4(
                    SYS_PREAD64,
                    *fd as usize,
                    buf as usize,
                    len,
                    offset as usize,
                )
            };
            if n != -EINTR {
                return ret(n);
            }
        }
    }

    pub fn write(fd: &Raw, data: &[u8]) -> Result<usize> {
        loop {
            // SAFETY: a slice is a valid readable region.
            let n =
                unsafe { syscall3(SYS_WRITE, *fd as usize, data.as_ptr() as usize, data.len()) };
            if n != -EINTR {
                return ret(n);
            }
        }
    }

    pub fn rename(from: &str, to: &str) -> Result<()> {
        // SAFETY: NUL-terminated paths.
        let r = with_cstr(from, |f| {
            with_cstr(to, |t| unsafe {
                syscall2(SYS_RENAME, f as usize, t as usize)
            })
        })??;
        ret(r).map(drop)
    }

    pub fn create_dir(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        ret(with_cstr(path, |p| unsafe {
            syscall2(SYS_MKDIR, p as usize, 0o777)
        })?)
        .map(drop)
    }

    pub fn remove_file(path: &str) -> Result<()> {
        // SAFETY: NUL-terminated path.
        ret(with_cstr(path, |p| unsafe {
            syscall1(SYS_UNLINK, p as usize)
        })?)
        .map(drop)
    }

    pub fn remove_dir_all(path: &str) -> Result<()> {
        let path = path.trim_end_matches('/');
        let (parent, name) = match path.rsplit_once('/') {
            Some(("", name)) => ("/", name),
            Some(parts) => parts,
            None => (".", path),
        };
        if matches!(name, "" | "." | "..") {
            return Err(Error(EINVAL as i32));
        }
        with_cstr(name, |name| {
            let parent = with_cstr(parent, |p| {
                open_at(AT_FDCWD, p, O_RDONLY | O_DIRECTORY).map(File)
            })??;
            remove_tree_at(parent.0, name, true)
        })?
    }

    /// Removes `name` (NUL-terminated) under the open directory `parent`; a directory is emptied first through
    /// its own descriptor, never following a link inside the tree.
    fn remove_tree_at(parent: Raw, name: *const u8, root: bool) -> Result<()> {
        let flags = match mode_at(parent, name, AT_SYMLINK_NOFOLLOW)? {
            S_IFDIR => {
                // Do not follow a link that replaced the directory since the stat.
                let dir = File(open_at(
                    parent as usize,
                    name,
                    O_RDONLY | O_DIRECTORY | O_NOFOLLOW,
                )?);
                // A heap buffer per level: the recursion stays off the stack.
                let mut buf = Vec::<MaybeUninit<u8>>::with_capacity(DENTS);
                // SAFETY: `MaybeUninit` needs no initialisation.
                unsafe { buf.set_len(DENTS) };
                for_each_entry(dir.0, &mut buf, |name, _| {
                    remove_tree_at(dir.0, name, false)
                })?;
                AT_REMOVEDIR
            }
            S_IFLNK => 0,
            _ if root => return Err(Error(ENOTDIR as i32)),
            _ => 0,
        };
        // SAFETY: parent remains open and name is NUL-terminated.
        ret(unsafe { syscall3(SYS_UNLINKAT, parent as usize, name as usize, flags) }).map(drop)
    }

    /// Calls `f(name, d_type)` for every entry of the open directory `fd` but `.` and `..`, reading the kernel's
    /// `linux_dirent64` records (`d_ino` u64, `d_off` i64, `d_reclen` u16, `d_type` u8, NUL-terminated
    /// `d_name`) into `buf`. `name` lives until `f` returns.
    fn for_each_entry(
        fd: Raw,
        buf: &mut [MaybeUninit<u8>],
        mut f: impl FnMut(*const u8, u8) -> Result<()>,
    ) -> Result<()> {
        loop {
            // SAFETY: the buffer is writable for its length.
            let n = ret(unsafe {
                syscall3(
                    SYS_GETDENTS64,
                    fd as usize,
                    buf.as_mut_ptr() as usize,
                    buf.len(),
                )
            })?;
            if n == 0 {
                return Ok(());
            }
            let base = buf.as_ptr().cast::<u8>();
            let mut off = 0;
            while off < n {
                // SAFETY: the kernel wrote `n` bytes of whole records; each name is NUL-terminated inside its record.
                unsafe {
                    let e = base.add(off);
                    off += e.add(16).cast::<u16>().read_unaligned() as usize;
                    let name = e.add(19);
                    let dot = *name == b'.'
                        && (*name.add(1) == 0 || (*name.add(1) == b'.' && *name.add(2) == 0));
                    if !dot {
                        f(name, *e.add(18))?;
                    }
                }
            }
        }
    }

    /// `newfstatat(dir, path, flags)`; `path` is NUL-terminated.
    fn stat_at(dir: usize, path: *const u8, flags: usize) -> Result<Stat> {
        let mut st = MaybeUninit::<Stat>::uninit();
        // SAFETY: NUL-terminated path, valid out pointer.
        ret(unsafe {
            syscall4(
                SYS_NEWFSTATAT,
                dir,
                path as usize,
                st.as_mut_ptr() as usize,
                flags,
            )
        })?;
        // SAFETY: the call succeeded, so it filled `st`.
        Ok(unsafe { st.assume_init() })
    }

    fn mode_at(parent: Raw, name: *const u8, flags: usize) -> Result<u32> {
        stat_at(parent as usize, name, flags).map(|st| st.mode & S_IFMT)
    }

    pub fn metadata(path: &str) -> Result<Metadata> {
        let st = with_cstr(path, |p| stat_at(AT_FDCWD, p, 0))??;
        let modified = (st.mtime.max(0) as u64) * 1_000_000_000 + st.mtime_nsec as u64;
        Ok(Metadata {
            len: st.size as u64,
            is_dir: st.mode & S_IFMT == S_IFDIR,
            modified,
        })
    }

    pub fn read_dir(path: &str) -> Result<Vec<DirEntry>> {
        let dir = File(with_cstr(path, |p| {
            open_at(AT_FDCWD, p, O_RDONLY | O_DIRECTORY)
        })??);
        let mut buf = [MaybeUninit::<u8>::uninit(); DENTS];
        let mut out = Vec::new();
        for_each_entry(dir.0, &mut buf, |name, ty| {
            let (is_link, is_dir) = match ty {
                DT_DIR => (false, true),
                DT_LNK => (true, mode_at(dir.0, name, 0) == Ok(S_IFDIR)),
                DT_UNKNOWN => match mode_at(dir.0, name, AT_SYMLINK_NOFOLLOW) {
                    Ok(S_IFLNK) => (true, mode_at(dir.0, name, 0) == Ok(S_IFDIR)),
                    Ok(S_IFDIR) => (false, true),
                    _ => (false, false),
                },
                _ => (false, false),
            };
            // SAFETY: `name` is NUL-terminated and alive for this call.
            let name = unsafe { CStr::from_ptr(name.cast()) };
            out.push(DirEntry {
                name: String::from_utf8_lossy(name.to_bytes()).into_owned(),
                is_dir,
                is_link,
            });
            Ok(())
        })?;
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

    fn with_wide<R>(path: &str, suffix: &str, f: impl FnOnce(*const u16) -> R) -> Result<R> {
        if path.as_bytes().contains(&0) || suffix.as_bytes().contains(&0) {
            return Err(Error(ERROR_INVALID_NAME as i32));
        }
        let mut units = path
            .encode_utf16()
            .chain(suffix.encode_utf16())
            .chain(core::iter::once(0));
        let mut stack = [0u16; 512];
        for dst in &mut stack {
            let Some(unit) = units.next() else {
                return Ok(f(stack.as_ptr()));
            };
            *dst = unit;
        }
        let Some(unit) = units.next() else {
            return Ok(f(stack.as_ptr()));
        };
        let mut heap = Vec::with_capacity(path.len() + suffix.len() + 1);
        heap.extend_from_slice(&stack);
        heap.push(unit);
        heap.extend(units);
        Ok(f(heap.as_ptr()))
    }

    fn check(ok: BOOL) -> Result<()> {
        if ok == 0 { Err(Error::last()) } else { Ok(()) }
    }

    pub fn open(path: &str, mode: Mode) -> Result<File> {
        let (access, disp) = match mode {
            Mode::Read => (GENERIC_READ, OPEN_EXISTING),
            Mode::Create => (GENERIC_WRITE, CREATE_ALWAYS),
        };
        with_wide(path, "", |p| {
            // SAFETY: NUL-terminated path.
            let h = unsafe {
                CreateFileW(
                    p,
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
        })?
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
        with_wide(from, "", |f| {
            with_wide(to, "", |t| {
                // SAFETY: both paths are NUL-terminated for the duration of the call.
                check(unsafe { MoveFileExW(f, t, MOVEFILE_REPLACE_EXISTING) })
            })?
        })?
    }

    pub fn create_dir(path: &str) -> Result<()> {
        with_wide(path, "", |p| {
            // SAFETY: NUL-terminated path.
            check(unsafe { CreateDirectoryW(p, null()) })
        })?
    }

    pub fn remove_file(path: &str) -> Result<()> {
        with_wide(path, "", |p| {
            // SAFETY: NUL-terminated path.
            check(unsafe { DeleteFileW(p) })
        })?
    }

    const TREE_ACCESS: DWORD = DELETE | FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES | SYNCHRONIZE;
    const TREE_SHARE: DWORD = FILE_SHARE_READ | FILE_SHARE_WRITE;

    struct TreeHandle(HANDLE);

    impl Drop for TreeHandle {
        fn drop(&mut self) {
            // SAFETY: this guard owns the open handle.
            unsafe { CloseHandle(self.0) };
        }
    }

    pub fn remove_dir_all(path: &str) -> Result<()> {
        if path.is_empty() {
            return Err(Error(ERROR_INVALID_NAME as i32));
        }
        with_wide(path, "", |p| {
            let mut stack = [0u16; 512];
            let mut heap = Vec::new();
            let mut buf = &mut stack[..];
            let len = loop {
                // SAFETY: p is NUL-terminated and buf is writable.
                let n = unsafe {
                    GetFullPathNameW(p, buf.len() as DWORD, buf.as_mut_ptr(), null_mut())
                };
                if n == 0 {
                    return Err(Error::last());
                }
                if (n as usize) < buf.len() {
                    break n as usize;
                }
                heap.resize(n as usize, 0);
                buf = &mut heap;
            };
            let mut end = null();
            // SAFETY: the successful call left a NUL-terminated absolute path.
            if unsafe { PathCchSkipRoot(buf.as_ptr(), &mut end) } < 0 {
                return Err(Error(ERROR_INVALID_NAME as i32));
            }
            // SAFETY: PathCchSkipRoot returned a pointer within buf.
            let root_len = unsafe { end.offset_from(buf.as_ptr()) } as usize;
            let mut len = len;
            while len > root_len && matches!(buf[len - 1], 47 | 92) {
                len -= 1;
            }
            if len <= root_len {
                return Err(Error(ERROR_DIRECTORY as i32));
            }
            buf[len] = 0;
            // SAFETY: the trimmed path is NUL-terminated.
            let h = unsafe {
                CreateFileW(
                    buf.as_ptr(),
                    TREE_ACCESS,
                    TREE_SHARE,
                    null(),
                    OPEN_EXISTING,
                    FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS,
                    null_mut(),
                )
            };
            if invalid(h) {
                return Err(Error::last());
            }
            remove_opened(&TreeHandle(h), true)
        })?
    }

    fn remove_opened(handle: &TreeHandle, root: bool) -> Result<()> {
        let mut info = core::mem::MaybeUninit::<FileAttributeTagInfo>::uninit();
        // SAFETY: live handle and a writable slot for the requested info class.
        check(unsafe {
            GetFileInformationByHandleEx(
                handle.0,
                FILE_ATTRIBUTE_TAG_INFO,
                info.as_mut_ptr().cast(),
                core::mem::size_of::<FileAttributeTagInfo>() as DWORD,
            )
        })?;
        // SAFETY: the query succeeded.
        let attributes = unsafe { info.assume_init() }.attributes;
        if attributes & FILE_ATTRIBUTE_REPARSE_POINT == 0 {
            if attributes & FILE_ATTRIBUTE_DIRECTORY != 0 {
                clear_dir(handle.0)?;
            } else if root {
                return Err(Error(ERROR_DIRECTORY as i32));
            }
        }
        let info = FileDispositionInfo { delete_file: 1 };
        // SAFETY: live handle and the disposition record for the requested class.
        check(unsafe {
            SetFileInformationByHandle(
                handle.0,
                FILE_DISPOSITION_INFO,
                (&raw const info).cast(),
                core::mem::size_of::<FileDispositionInfo>() as DWORD,
            )
        })
    }

    fn clear_dir(handle: HANDLE) -> Result<()> {
        let mut buf = [0u64; 512];
        loop {
            // SAFETY: live directory handle and an aligned, writable enumeration buffer.
            let ok = unsafe {
                GetFileInformationByHandleEx(
                    handle,
                    FILE_FULL_DIRECTORY_RESTART_INFO,
                    buf.as_mut_ptr().cast(),
                    core::mem::size_of_val(&buf) as DWORD,
                )
            };
            if ok == 0 {
                let err = last_error();
                return if err as DWORD == ERROR_NO_MORE_FILES {
                    Ok(())
                } else {
                    Err(Error(err))
                };
            }
            let mut record = buf.as_ptr().cast::<FileFullDirInfo>();
            let mut removed = false;
            loop {
                // SAFETY: successful enumeration returned aligned records with inline UTF-16 names.
                let (name, next) = unsafe {
                    let name = core::slice::from_raw_parts(
                        (&raw const (*record).file_name).cast::<u16>(),
                        (*record).file_name_length as usize / 2,
                    );
                    (name, (*record).next_entry_offset)
                };
                if !matches!(name, [46] | [46, 46]) {
                    remove_opened(&open_child(handle, name)?, false)?;
                    removed = true;
                }
                if next == 0 {
                    break;
                }
                // SAFETY: a nonzero offset points to the next returned record.
                record = unsafe { record.byte_add(next as usize) };
            }
            if !removed {
                return Ok(());
            }
        }
    }

    fn open_child(parent: HANDLE, name: &[u16]) -> Result<TreeHandle> {
        let bytes = core::mem::size_of_val(name) as u16;
        let name = UnicodeString {
            length: bytes,
            maximum_length: bytes,
            buffer: name.as_ptr(),
        };
        let attrs = ObjectAttributes {
            length: core::mem::size_of::<ObjectAttributes>() as u32,
            root_directory: parent,
            object_name: &name,
            attributes: 0,
            security_descriptor: null(),
            security_quality_of_service: null(),
        };
        let mut io = core::mem::MaybeUninit::<IoStatusBlock>::uninit();
        let mut h = null_mut();
        // SAFETY: the parent is live and the counted name and outputs live through the synchronous open.
        let status = unsafe {
            NtOpenFile(
                &mut h,
                TREE_ACCESS,
                &attrs,
                io.as_mut_ptr(),
                TREE_SHARE,
                FILE_OPEN_REPARSE_POINT
                    | FILE_OPEN_FOR_BACKUP_INTENT
                    | FILE_SYNCHRONOUS_IO_NONALERT,
            )
        };
        if status < 0 {
            // SAFETY: converts an NTSTATUS value to a Win32 error.
            Err(Error(unsafe { RtlNtStatusToDosError(status) } as i32))
        } else {
            Ok(TreeHandle(h))
        }
    }

    pub fn metadata(path: &str) -> Result<Metadata> {
        let mut d = core::mem::MaybeUninit::<WIN32_FILE_ATTRIBUTE_DATA>::uninit();
        with_wide(path, "", |p| {
            // SAFETY: NUL-terminated path, valid out pointer.
            check(unsafe { GetFileAttributesExW(p, GET_FILE_EX_INFO_STANDARD, d.as_mut_ptr()) })
        })??;
        // SAFETY: the call succeeded.
        let d = unsafe { d.assume_init() };
        Ok(Metadata {
            len: (u64::from(d.size_high) << 32) | u64::from(d.size_low),
            is_dir: d.attributes & FILE_ATTRIBUTE_DIRECTORY != 0,
            modified: d.write.ticks().saturating_sub(FILETIME_UNIX_EPOCH) * 100,
        })
    }

    pub fn read_dir(path: &str) -> Result<Vec<DirEntry>> {
        let suffix = if path.is_empty() || path.ends_with(['/', '\\']) {
            "*"
        } else {
            "/*"
        };
        let mut data = core::mem::MaybeUninit::<WIN32_FIND_DATAW>::uninit();
        let h = with_wide(path, suffix, |p| {
            // SAFETY: NUL-terminated pattern, valid out pointer.
            let h = unsafe {
                FindFirstFileExW(
                    p,
                    FIND_EX_INFO_BASIC,
                    data.as_mut_ptr(),
                    FIND_EX_SEARCH_NAME_MATCH,
                    null(),
                    FIND_FIRST_EX_LARGE_FETCH,
                )
            };
            if invalid(h) {
                Err(Error::last())
            } else {
                Ok(h)
            }
        })??;
        let mut out = Vec::new();
        loop {
            // SAFETY: the last find call filled `data`.
            let d = unsafe { &*data.as_ptr() };
            let len = d
                .file_name
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(d.file_name.len());
            let name = &d.file_name[..len];
            if !matches!(name, [46] | [46, 46]) {
                out.push(DirEntry {
                    name: String::from_utf16_lossy(name),
                    is_dir: d.attributes & FILE_ATTRIBUTE_DIRECTORY != 0,
                    is_link: d.attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0,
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
