use alloc::alloc;
#[cfg(feature = "object-allocator")]
use core::alloc::GlobalAlloc;
use core::alloc::Layout;

/// Backing storage for the objects in one arena. The default uses the Rust
/// global allocator. Each arena keeps its backing until its last object is freed.
#[derive(Clone, Copy, Default)]
pub struct ObjectAllocator {
    #[cfg(feature = "object-allocator")]
    custom: Option<&'static (dyn GlobalAlloc + Sync)>,
}

impl ObjectAllocator {
    /// Use this allocator for GC headers and their payloads, including roots
    /// allocated while constructing the arena. Collector bookkeeping continues
    /// to use the global allocator.
    #[cfg(feature = "object-allocator")]
    pub fn custom(allocator: &'static (dyn GlobalAlloc + Sync)) -> Self {
        Self {
            custom: Some(allocator),
        }
    }

    /// # Safety
    /// The caller must provide a nonzero layout and return the resulting block
    /// through the same backing allocator.
    #[inline]
    pub(crate) unsafe fn allocate(self, layout: Layout) -> *mut u8 {
        #[cfg(feature = "object-allocator")]
        if let Some(custom) = self.custom {
            // SAFETY: the caller supplies the valid nonzero GC object layout.
            return unsafe { custom.alloc(layout) };
        }
        // SAFETY: the same nonzero layout is valid for the global allocator.
        unsafe { alloc::alloc(layout) }
    }

    /// # Safety
    /// The pointer must still be live and must have been allocated with this
    /// layout by the same arena backing.
    #[inline]
    pub(crate) unsafe fn deallocate(self, ptr: *mut u8, layout: Layout) {
        #[cfg(feature = "object-allocator")]
        if let Some(custom) = self.custom {
            // SAFETY: the owning context supplies the allocator that created
            // this still-live block and the layout recorded by its type.
            unsafe { custom.dealloc(ptr, layout) };
            return;
        }
        // SAFETY: this backing used the global allocation function for this block.
        unsafe { alloc::dealloc(ptr, layout) };
    }
}
