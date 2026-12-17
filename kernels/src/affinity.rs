//! Thread placement for Windows x64 packet pools.
pub(crate) fn process_mask() -> Option<usize> {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetProcessAffinityMask(
            process: *mut c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
    }
    let (mut process_mask, mut system_mask) = (0usize, 0usize);
    // Both masks are writable pointer-sized words. GetCurrentProcess
    // returns a pseudo-handle valid for the duration of this call.
    let ok =
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) };
    (ok != 0 && process_mask != 0).then_some(process_mask)
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod smt {
    use std::mem::size_of;

    // Windows x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION and GROUP_AFFINITY.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProcessorInfo {
        mask: usize,
        relationship: u32,
        data: [u64; 2],
    }

    #[repr(C)]
    #[derive(Default)]
    struct GroupAffinity {
        mask: usize,
        group: u16,
        reserved: [u16; 3],
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetActiveProcessorGroupCount() -> u16;
        fn GetLogicalProcessorInformation(buffer: *mut ProcessorInfo, bytes: *mut u32) -> i32;
        fn GetThreadGroupAffinity(thread: isize, affinity: *mut GroupAffinity) -> i32;
        fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
    }
    const CURRENT_THREAD: isize = -2;

    // The FFI layouts above match Windows x64. Both query buffers remain
    // writable for the duration of their calls. The thread handle is a
    // pseudo-handle and requires no close.
    pub(crate) fn physical_cores() -> Option<usize> {
        let mut thread = GroupAffinity::default();
        // A single mask cannot represent threads spanning processor groups.
        if unsafe { GetActiveProcessorGroupCount() } != 1 {
            return None;
        }
        if unsafe { GetThreadGroupAffinity(CURRENT_THREAD, &mut thread) } == 0 {
            return None;
        }
        let allowed = thread.mask & super::process_mask()?;
        let mut bytes = 0;
        unsafe { GetLogicalProcessorInformation(std::ptr::null_mut(), &mut bytes) };
        let len = bytes as usize;
        if len == 0 || !len.is_multiple_of(size_of::<ProcessorInfo>()) {
            return None;
        }
        let mut info = vec![ProcessorInfo::default(); len / size_of::<ProcessorInfo>()];
        if unsafe { GetLogicalProcessorInformation(info.as_mut_ptr(), &mut bytes) } == 0 {
            return None;
        }
        // RelationProcessorCore = 0. Select one allowed SMT sibling per physical core.
        let mut cores = 0;
        for r in info.iter().filter(|r| r.relationship == 0) {
            // Leave asymmetric topologies and restricted pools to the scheduler.
            let available = r.mask & allowed;
            if r.mask.count_ones() != 2 || available == 0 {
                return None;
            }
            cores |= available & available.wrapping_neg();
        }
        Some(cores)
    }

    // A saved affinity belongs to the invoking thread. Never move the guard.
    pub struct Guard(usize, std::marker::PhantomData<*mut ()>);

    impl Guard {
        pub(crate) fn enter(mask: usize) -> Self {
            Self(
                unsafe { SetThreadAffinityMask(CURRENT_THREAD, mask) },
                std::marker::PhantomData,
            )
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            if self.0 != 0 {
                unsafe { SetThreadAffinityMask(CURRENT_THREAD, self.0) };
            }
        }
    }

    /// Limit the file workers to one hardware thread per physical core. Keep
    /// enough cores for the input and output stages. The caller's mask
    /// is restored on exit, including on a failed read or write.
    #[cfg(tola_file)]
    #[derive(Clone, Copy)]
    pub struct FileCores(usize);

    #[cfg(tola_file)]
    impl FileCores {
        pub fn new(workers: usize) -> Option<Self> {
            if !(4..=62).contains(&workers) {
                return None;
            }
            let mask = physical_cores()?;
            (mask.count_ones() as usize >= workers + 2).then_some(Self(mask))
        }

        pub fn enter(self) -> Guard {
            Guard::enter(self.0)
        }
    }
}
