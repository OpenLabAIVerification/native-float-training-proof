//! Anchored owner-only proof output. The directory already exists; no path
//! traversal, symlink following, hardlink overwrite, or Git-local output.
#[cfg(unix)]
pub fn create(directory: &str, filename: &str) -> Result<std::fs::File, String> {
    use std::{
        ffi::CString,
        fs::File,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::fs::MetadataExt,
        },
        path::{Component, Path},
    };
    #[cfg(target_os = "macos")]
    const DIRECTORY: i32 = 0x100000;
    #[cfg(target_os = "macos")]
    const NOFOLLOW: i32 = 0x100;
    #[cfg(target_os = "macos")]
    const CREATE: i32 = 0x200;
    #[cfg(target_os = "macos")]
    const EXCL: i32 = 0x800;
    #[cfg(target_os = "macos")]
    const NONBLOCK: i32 = 4;
    #[cfg(target_os = "linux")]
    const DIRECTORY: i32 = 0x10000;
    #[cfg(target_os = "linux")]
    const NOFOLLOW: i32 = 0x20000;
    #[cfg(target_os = "linux")]
    const CREATE: i32 = 0x40;
    #[cfg(target_os = "linux")]
    const EXCL: i32 = 0x80;
    #[cfg(target_os = "linux")]
    const NONBLOCK: i32 = 0x800;
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    compile_error!("private proof output supports reviewed macOS/Linux openat flags only");
    unsafe extern "C" {
        fn openat(fd: i32, path: *const std::ffi::c_char, flags: i32, ...) -> i32;
        fn geteuid() -> u32;
    }
    fn open(fd: i32, name: &str, flags: i32, mode: u32) -> Result<File, String> {
        let name = CString::new(name).map_err(|_| "private output component")?;
        // SAFETY: CString is live and NUL-terminated, fd is an owned directory,
        // and mode is supplied for the C variadic O_CREAT contract.
        let result = unsafe { openat(fd, name.as_ptr(), flags, mode) };
        if result < 0 {
            return Err("private output safe open".into());
        }
        // SAFETY: openat returned a fresh owned descriptor.
        Ok(unsafe { File::from_raw_fd(result) })
    }
    fn policy(file: &File, uid: u32, terminal: bool) -> Result<(), String> {
        let m = file
            .metadata()
            .map_err(|_| "private output directory metadata")?;
        let mode = m.mode() & 0o7777;
        if !m.is_dir()
            || !(m.uid() == 0 || m.uid() == uid)
            || (mode & 0o022 != 0 && mode & 0o1000 == 0)
            || (terminal && (m.uid() != uid || mode & 0o777 != 0o700))
        {
            return Err("private output directory policy".into());
        }
        let git = CString::new(".git").map_err(|_| "private output metadata")?;
        // SAFETY: fixed valid CString, owned descriptor; no O_CREAT.
        let result = unsafe { openat(file.as_raw_fd(), git.as_ptr(), NOFOLLOW | NONBLOCK, 0u32) };
        if result >= 0 {
            drop(unsafe { File::from_raw_fd(result) });
            return Err("private output outside Git".into());
        }
        if std::io::Error::last_os_error().raw_os_error() != Some(2) {
            return Err("private output Git boundary check".into());
        }
        Ok(())
    }
    let path = Path::new(directory);
    if !path.is_absolute()
        || filename.is_empty()
        || filename.len() > 128
        || filename.starts_with('.')
        || !filename
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err("private output path or filename".into());
    }
    let mut parts = Vec::new();
    for c in path.components() {
        match c {
            Component::RootDir => (),
            Component::Normal(s) => {
                parts.push(s.to_str().ok_or("private output directory encoding")?)
            }
            _ => return Err("private output path traversal".into()),
        }
    }
    // Root itself is public and trusted; all subsequent opens are relative to
    // an already-open directory and refuse symlinks.
    let mut parent = File::open("/").map_err(|_| "private output root directory")?;
    let uid = unsafe { geteuid() };
    policy(&parent, uid, false)?;
    for part in parts {
        parent = open(parent.as_raw_fd(), part, DIRECTORY | NOFOLLOW, 0)?;
        policy(&parent, uid, false)?;
    }
    policy(&parent, uid, true)?;
    let file = open(
        parent.as_raw_fd(),
        filename,
        2 | CREATE | EXCL | NOFOLLOW,
        0o600,
    )?;
    let m = file
        .metadata()
        .map_err(|_| "private output file metadata")?;
    if !m.is_file() || m.uid() != uid || m.mode() & 0o777 != 0o600 || m.nlink() != 1 {
        return Err("private output file policy".into());
    }
    parent
        .sync_all()
        .map_err(|_| "private output directory fsync")?;
    Ok(file)
}
#[cfg(not(unix))]
pub fn create(_directory: &str, _filename: &str) -> Result<std::fs::File, String> {
    Err("private proof output requires reviewed Unix filesystem rules".into())
}

#[cfg(all(test, unix))]
mod tests {
    use super::create;
    use std::{
        fs,
        io::{Read, Seek, SeekFrom, Write},
        os::unix::fs::{DirBuilderExt, PermissionsExt, symlink},
        path::PathBuf,
    };
    struct Directory(PathBuf);
    impl Directory {
        fn new() -> Self {
            #[cfg(target_os = "macos")]
            let base = "/private/tmp";
            #[cfg(target_os = "linux")]
            let base = "/tmp";
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = PathBuf::from(base).join(format!(
                "tiny792-private-output-test-{}-{nonce}",
                std::process::id()
            ));
            fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
            Self(path)
        }
        fn name(&self) -> &str {
            self.0.to_str().unwrap()
        }
    }
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn private_output_same_descriptor_write_read_and_no_overwrite() {
        let dir = Directory::new();
        let mut file = create(dir.name(), "pilot.proof").unwrap();
        file.write_all(b"synthetic-public-test").unwrap();
        file.sync_all().unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        let mut text = String::new();
        file.read_to_string(&mut text).unwrap();
        assert_eq!(text, "synthetic-public-test");
        assert!(create(dir.name(), "pilot.proof").is_err());
    }
    #[test]
    fn private_output_refuses_links_public_mode_git_and_traversal() {
        let dir = Directory::new();
        let _file = create(dir.name(), "original.proof").unwrap();
        symlink(dir.0.join("original.proof"), dir.0.join("symlink.proof")).unwrap();
        fs::hard_link(dir.0.join("original.proof"), dir.0.join("hardlink.proof")).unwrap();
        assert!(create(dir.name(), "symlink.proof").is_err());
        assert!(create(dir.name(), "hardlink.proof").is_err());
        assert!(create(dir.name(), "../escape.proof").is_err());
        assert!(create(&format!("{}/../", dir.name()), "escape.proof").is_err());
        fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(create(dir.name(), "public-mode.proof").is_err());
        fs::set_permissions(&dir.0, fs::Permissions::from_mode(0o700)).unwrap();
        fs::create_dir(dir.0.join(".git")).unwrap();
        assert!(create(dir.name(), "in-git.proof").is_err());
    }
}
