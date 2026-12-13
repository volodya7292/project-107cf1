use std::sync::Arc;

use ash::vk;

use crate::device::DeviceWrapper;

pub struct Fence {
    pub(crate) device_wrapper: Arc<DeviceWrapper>,
    pub(crate) native: vk::Fence,
    pub(crate) pending_signal: bool,
}

impl Fence {
    pub(crate) fn reset(&mut self) -> Result<(), vk::Result> {
        unsafe { self.device_wrapper.native.reset_fences(&[self.native])? };
        self.pending_signal = false;
        Ok(())
    }

    pub(crate) fn mark_pending(&mut self) {
        self.pending_signal = true;
    }

    pub(crate) fn wait(&mut self) -> Result<(), vk::Result> {
        unsafe {
            self.device_wrapper
                .native
                .wait_for_fences(&[self.native], true, u64::MAX)?
        };
        self.pending_signal = false;
        Ok(())
    }

    pub(crate) fn wait_if_pending(&mut self) -> Result<(), vk::Result> {
        if self.pending_signal {
            self.wait()?;
        }
        Ok(())
    }

    pub(crate) fn wait_and_reset(&mut self) -> Result<(), vk::Result> {
        self.wait_if_pending()?;
        self.reset()
    }
}

impl Drop for Fence {
    fn drop(&mut self) {
        if self.pending_signal {
            let _ = self.wait();
        }
        unsafe { self.device_wrapper.native.destroy_fence(self.native, None) };
    }
}
