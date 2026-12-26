//! Direct Metal reconstruction into page-aligned, unlinked POSIX shared memory.
//! Blender reads after tracer exit, or after each fenced FILM response in live mode.
use super::{Buffer, Device, MTLResourceOptions, Result};
use objc2_metal::MTLDevice;
use std::{ffi::c_void, ptr::NonNull};

pub(super) fn frames(d: &Device, name: &str, bytes: usize, count: u32, eligible: bool) -> Result<Option<Vec<Buffer>>> {
    let Some(raw) = std::env::var_os(name) else {
        return Ok(None);
    };
    let fd = raw
        .to_str()
        .and_then(|x| x.parse::<i32>().ok())
        .filter(|&n| n >= 3)
        .ok_or("invalid shared descriptor")?;
    if !eligible {
        return Err("shared film requires full-frame reconstruction".into());
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page <= 0 {
        return Err("bad page size".into());
    }
    let stride = bytes.next_multiple_of(page as usize);
    let length = stride
        .checked_mul(count as usize)
        .filter(|&n| stride <= 1 << 30 && n <= 3 << 30)
        .ok_or("shared film budget")?;
    let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
    if unsafe { libc::fstat(fd, st.as_mut_ptr()) } != 0 {
        return Err("missing shared film".into());
    }
    let st = unsafe { st.assume_init() };
    // Darwin shm descriptors have no file type, inode or remaining links.
    if st.st_mode & libc::S_IFMT != 0 || st.st_nlink != 0 || st.st_ino != 0 || st.st_size != length as i64 {
        return Err("shared film allocation mismatch".into());
    }
    let mut buffers = Vec::new();
    for i in 0..count {
        // Distinct mappings let Metal hold each frame past completion until it
        // releases the corresponding buffer. No accesses through a Rust slice
        // until the last command buffer writing to this frame has completed.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                stride,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                (stride * i as usize) as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().to_string());
        }
        let unmap = block2::RcBlock::new(|p: NonNull<c_void>, len: usize| unsafe {
            libc::munmap(p.as_ptr(), len);
        });
        let buffer = unsafe {
            d.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr).ok_or("null film mapping")?,
                stride,
                MTLResourceOptions::StorageModeShared,
                Some(&unmap),
            )
        };
        let Some(buffer) = buffer else {
            unsafe {
                libc::munmap(ptr, stride);
            }
            return Err("Metal cannot bind shared film".into());
        };
        buffers.push(buffer);
    }
    Ok(Some(buffers))
}
