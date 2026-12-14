use crate::platform::{Platform, PlatformImpl};
use common::MO_SEQCST;
use common::parking_lot::Mutex;
use core_foundation::runloop::{CFRunLoopGetMain, CFRunLoopWakeUp};
use core_graphics::display::{CGDisplay, CGDisplayMode, kDisplayModeNativeFlag};
use objc2::runtime::{AnyClass, AnyObject, Imp, Sel};
use objc2::{class, msg_send, sel};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::{mem, ptr};
use winit::monitor::MonitorHandle;
use winit::platform::macos::MonitorHandleExtMacOS;

const MM_PER_INCH: f64 = 25.4;
/// `NSApplicationTerminateReply::NSTerminateCancel`
const NS_TERMINATE_CANCEL: usize = 0;

static QUIT_FLAG: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

/// Intercepts Cmd+Q / Menu Quit / Dock Quit (`-[NSApplication terminate:]`) so AppKit does not
/// call C `exit(0)` behind Rust's back (which skips stack unwinding, leaves background threads
/// running, and crashes Vulkan Validation Layers in `atexit`).
unsafe extern "C-unwind" fn application_should_terminate(
    _this: *mut AnyObject,
    _cmd: Sel,
    _sender: *mut AnyObject,
) -> usize {
    if let Some(do_stop) = QUIT_FLAG.lock().as_ref() {
        do_stop.store(true, MO_SEQCST);
    }
    unsafe {
        CFRunLoopWakeUp(CFRunLoopGetMain());
    }
    NS_TERMINATE_CANCEL
}

impl PlatformImpl for Platform {
    fn get_monitor_dpi(monitor: &MonitorHandle) -> Option<u32> {
        let display = CGDisplay::new(monitor.native_id());

        let modes = CGDisplayMode::all_display_modes(display.id, ptr::null())?;

        let native_mode = modes.iter().find(|mode| {
            let flags = mode.io_flags();
            flags & kDisplayModeNativeFlag != 0
        })?;

        let screen_size = display.screen_size();
        let width_inches = screen_size.width / MM_PER_INCH;
        let width_pixels = native_mode.width();

        let dpi = (width_pixels as f64 / width_inches).ceil() as u32;

        // Do not destroy display modes because they are referenced by `CGDisplayMode::all_display_modes`
        for mode in modes {
            std::mem::forget(mode);
        }

        Some(dpi)
    }

    fn install_quit_handler(do_stop: &Arc<AtomicBool>) {
        *QUIT_FLAG.lock() = Some(Arc::clone(do_stop));

        unsafe {
            let app: *mut AnyObject = msg_send![class!(NSApplication), sharedApplication];
            if app.is_null() {
                return;
            }
            let delegate: *mut AnyObject = msg_send![app, delegate];
            if delegate.is_null() {
                return;
            }
            let delegate_cls: *mut AnyClass = msg_send![delegate, class];
            if delegate_cls.is_null() {
                return;
            }

            let imp: Imp = mem::transmute::<
                unsafe extern "C-unwind" fn(*mut AnyObject, Sel, *mut AnyObject) -> usize,
                Imp,
            >(application_should_terminate);
            objc2::ffi::class_replaceMethod(
                delegate_cls,
                sel!(applicationShouldTerminate:),
                imp,
                c"Q@:@".as_ptr(),
            );

            // Re-bind the delegate so NSApplication refreshes any cached delegate selector flags.
            // Retain temporarily because `-[NSApplication delegate]` is unretained (`assign`/`weak`).
            let _: *mut AnyObject = msg_send![delegate, retain];
            let null_delegate: *mut AnyObject = ptr::null_mut();
            let () = msg_send![app, setDelegate: null_delegate];
            let () = msg_send![app, setDelegate: delegate];
            let () = msg_send![delegate, release];
        }
    }
}
