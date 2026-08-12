//! The smallest possible proof that the GPU path works end to end.
//!
//! There is no finance in this module. It adds two slices of `f32`
//! element-wise, and its only job is to establish that the whole chain --
//! host allocation, upload to the device, kernel launch, read back, decode --
//! functions on the machine in front of you. When a Monte Carlo kernel
//! produces zeros or hangs, running this first tells you whether the problem
//! is the algorithm or the toolchain.
//!
//! The backend is chosen entirely by the caller's `R`. The same kernel source
//! compiles to Metal, to Vulkan and to CUDA with no edit, which is the
//! property that makes CubeCL worth using: pass `WgpuRuntime` on a Mac and
//! `CudaRuntime` on a workstation and compare the outputs.

use core::fmt::{Display, Formatter};

use cubecl::prelude::*;

/// Adds `lhs` and `rhs` element-wise on the device, returning the result.
///
/// Errors rather than panics on every reachable failure: mismatched input
/// lengths, an element count that cannot address a launch grid, and a failed
/// read back from the device.
pub fn run<R: Runtime>(
    device: &R::Device,
    lhs: &[f32],
    rhs: &[f32],
) -> Result<Vec<f32>, SmokeTestError> {
    if lhs.len() != rhs.len() {
        return Err(SmokeTestError::LengthMismatch {
            lhs_length: lhs.len(),
            rhs_length: rhs.len(),
        });
    }

    let element_count = lhs.len();
    if element_count == 0 {
        return Ok(Vec::new());
    }

    let Ok(thread_count) = u32::try_from(element_count) else {
        return Err(SmokeTestError::ElementCountTooLarge { element_count });
    };
    let Some(output_size_in_bytes) = element_count.checked_mul(core::mem::size_of::<f32>()) else {
        return Err(SmokeTestError::OutputSizeOverflow { element_count });
    };

    let client = R::client(device);
    let left_input_handle = client.create_from_slice(f32::as_bytes(lhs));
    let right_input_handle = client.create_from_slice(f32::as_bytes(rhs));
    let output_handle = client.empty(output_size_in_bytes);

    // `ArrayArg::from_raw_parts` is unsafe because it asserts that the handle
    // really does address `element_count` elements of the kernel's element
    // type; CubeCL cannot check that for us. Every handle below was created
    // immediately above from a slice of exactly `element_count` `f32`s, or
    // allocated as `element_count * size_of::<f32>()` bytes, so the claim
    // holds. The kernel itself is launched through the checked `launch`
    // rather than `launch_unchecked`, so the indexing inside it is still
    // bounds-guarded.
    //
    // This is the only `unsafe` in the crate, which is why the lint is `deny`
    // at the crate root rather than `forbid`: CubeCL's handle-binding API
    // cannot be reached without it.
    #[allow(unsafe_code)]
    unsafe {
        elementwise_add::launch::<f32, R>(
            &client,
            CubeCount::Static(thread_count.div_ceil(CUBE_DIMENSION), 1, 1),
            CubeDim::new_1d(CUBE_DIMENSION),
            ArrayArg::from_raw_parts(left_input_handle, element_count),
            ArrayArg::from_raw_parts(right_input_handle, element_count),
            ArrayArg::from_raw_parts(output_handle.clone(), element_count),
        );
    }

    let output_bytes = client
        .read_one(output_handle)
        .map_err(SmokeTestError::DeviceRead)?;
    Ok(f32::from_bytes(&output_bytes).to_vec())
}

/// A failure of the GPU round trip.
#[derive(Debug)]
pub enum SmokeTestError {
    /// The two inputs had different lengths, so there is no element-wise sum.
    LengthMismatch {
        /// Length of the left input.
        lhs_length: usize,
        /// Length of the right input.
        rhs_length: usize,
    },
    /// The input is longer than a launch grid can address.
    ElementCountTooLarge {
        /// The rejected element count.
        element_count: usize,
    },
    /// The output buffer size overflowed while being computed.
    OutputSizeOverflow {
        /// The element count whose byte size overflowed.
        element_count: usize,
    },
    /// The device could not return the output buffer to the host.
    DeviceRead(cubecl::server::ServerError),
}

impl Display for SmokeTestError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch {
                lhs_length,
                rhs_length,
            } => write!(
                formatter,
                "element-wise add needs equal lengths, got {lhs_length} and {rhs_length}"
            ),
            Self::ElementCountTooLarge { element_count } => write!(
                formatter,
                "{element_count} elements exceed the addressable launch grid"
            ),
            Self::OutputSizeOverflow { element_count } => write!(
                formatter,
                "the output buffer for {element_count} elements overflows a byte count"
            ),
            Self::DeviceRead(error) => write!(
                formatter,
                "reading the output buffer back from the device failed: {error:?}"
            ),
        }
    }
}

impl core::error::Error for SmokeTestError {}

/// How many threads a launched cube contains. Anything not covered by an exact
/// multiple is handled by the bounds check inside the kernel.
const CUBE_DIMENSION: u32 = 32;

/// Writes `lhs[index] + rhs[index]` into `output[index]` for every element.
///
/// The bounds check is what lets the launch round the cube count up: threads
/// past the end of the arrays do nothing.
#[cube(launch)]
fn elementwise_add<F: Float>(lhs: &Array<F>, rhs: &Array<F>, output: &mut Array<F>) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = lhs[ABSOLUTE_POS] + rhs[ABSOLUTE_POS];
    }
}
