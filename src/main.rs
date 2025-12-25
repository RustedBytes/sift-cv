use clap::Parser;
use image::GenericImageView;
use image::ImageReader;
use serde::Serialize;
use std::error::Error;
use std::f32::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};

// --- CONSTANTS ---
const SIFT_SIGMA: f32 = 1.6;
const SIFT_INIT_SIGMA: f32 = 0.5; // Assumed blur of input image
const NUM_SCALES: usize = 3; // 's' in paper
const CONTRAST_THRESH: f32 = 0.04; // Threshold for peak response
const EDGE_THRESH: f32 = 10.0; // r in paper
const MAX_INTERP_STEPS: usize = 5;
const ORI_HIST_BINS: usize = 36;
const DESC_HIST_BINS: usize = 8;
const DESC_WIDTH: usize = 4; // 4x4 spatial grid

/// Represents a grayscale image in floating point precision.
/// Flattened Vec for cache locality.
#[derive(Clone, Debug)]
pub struct Image {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Image {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self, String> {
        if data.len() != width * height {
            return Err(format!(
                "Dim mismatch: {} != {}x{}",
                data.len(),
                width,
                height
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Safe pixel access with clamping (Neumann boundary condition)
    pub fn get_clamped(&self, x: isize, y: isize) -> f32 {
        let cx = x.clamp(0, (self.width - 1) as isize) as usize;
        let cy = y.clamp(0, (self.height - 1) as isize) as usize;
        self.data[cy * self.width + cx]
    }

    /// Subsamples image by factor of 2 (Nearest Neighbor for speed, effectively).
    pub fn half_sample(&self) -> Image {
        let w2 = self.width / 2;
        let h2 = self.height / 2;
        let mut data = Vec::with_capacity(w2 * h2);

        for y in 0..h2 {
            for x in 0..w2 {
                // Taking pixel (2x, 2y)
                data.push(self.data[(2 * y) * self.width + (2 * x)]);
            }
        }

        Image {
            width: w2,
            height: h2,
            data,
        }
    }

    /// Computes gradient magnitude and orientation at (x, y)
    pub fn get_gradient(&self, x: usize, y: usize) -> (f32, f32) {
        let val_xp = self.get_clamped(x as isize + 1, y as isize);
        let val_xm = self.get_clamped(x as isize - 1, y as isize);
        let val_yp = self.get_clamped(x as isize, y as isize + 1);
        let val_ym = self.get_clamped(x as isize, y as isize - 1);

        let dx = val_xp - val_xm;
        let dy = val_yp - val_ym;

        let mag = (dx * dx + dy * dy).sqrt();
        let ori = dy.atan2(dx); // Result in -PI to PI
        (mag, ori)
    }

    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn Error>> {
        let img = ImageReader::open(path)?.with_guessed_format()?.decode()?;
        let (width, height) = img.dimensions();
        let gray_image = img.to_luma8();
        let data: Vec<f32> = gray_image
            .as_raw()
            .iter()
            .map(|&p| p as f32 / 255.0)
            .collect();
        Ok(Self {
            width: width as usize,
            height: height as usize,
            data,
        })
    }
}

/// A fully qualified SIFT keypoint with descriptor.
#[derive(Debug, Clone, Serialize)]
pub struct Keypoint {
    pub x: f32,
    pub y: f32,
    pub sigma: f32,       // Absolute scale
    pub scale_idx: usize, // Internal index
    pub octave: usize,
    pub response: f32,
    pub angle: f32,           // Radians
    pub descriptor: Vec<f32>, // 128-element vector
}

#[derive(Parser, Debug)]
#[command(name = "sift-rust", version, about = "Full SIFT Implementation")]
struct Args {
    input_dir: PathBuf,
    output_dir: PathBuf,
}

// --- CORE ALGORITHMS ---

fn gaussian_blur(image: &Image, sigma: f32) -> Image {
    // Optimizations: Separable kernel, precomputed width
    let radius = (4.0 * sigma).ceil() as usize; // 4*sigma for better precision than 3
    let width = 2 * radius + 1;
    let mut kernel = Vec::with_capacity(width);
    let sigma2 = 2.0 * sigma * sigma;
    let norm = 1.0 / (2.0 * PI * sigma * sigma).sqrt();

    let mut sum = 0.0;
    for i in 0..width {
        let x = (i as isize - radius as isize) as f32;
        let val = norm * (-x * x / sigma2).exp();
        kernel.push(val);
        sum += val;
    }
    kernel.iter_mut().for_each(|x| *x /= sum);

    // Horizontal
    let mut h_data = vec![0.0; image.data.len()];
    for y in 0..image.height {
        let row_start = y * image.width;
        for x in 0..image.width {
            let mut acc = 0.0;
            for (ki, &kval) in kernel.iter().enumerate() {
                let ix = x as isize + ki as isize - radius as isize;
                let sample_x = ix.clamp(0, (image.width - 1) as isize) as usize;
                acc += image.data[row_start + sample_x] * kval;
            }
            h_data[row_start + x] = acc;
        }
    }

    // Vertical
    let mut v_data = vec![0.0; image.data.len()];
    for y in 0..image.height {
        for x in 0..image.width {
            let mut acc = 0.0;
            for (ki, &kval) in kernel.iter().enumerate() {
                let iy = y as isize + ki as isize - radius as isize;
                let sample_y = iy.clamp(0, (image.height - 1) as isize) as usize;
                acc += h_data[sample_y * image.width + x] * kval;
            }
            v_data[y * image.width + x] = acc;
        }
    }

    Image {
        width: image.width,
        height: image.height,
        data: v_data,
    }
}

fn subtract_images(img1: &Image, img2: &Image) -> Image {
    let data = img1
        .data
        .iter()
        .zip(img2.data.iter())
        .map(|(a, b)| a - b)
        .collect();
    Image {
        width: img1.width,
        height: img1.height,
        data,
    }
}

/// The complete SIFT Pipeline
fn detect_sift_keypoints(input_img: &Image) -> Vec<Keypoint> {
    let mut keypoints = Vec::new();

    // 1. Initial Image Preparation (Upsampling could go here, skipping for simplicity)
    // We assume input_img is at octave 0.
    // Calculate initial sigma diff needed
    let k = 2.0_f32.powf(1.0 / NUM_SCALES as f32);
    let mut current_img = if SIFT_INIT_SIGMA < SIFT_SIGMA {
        let sig_diff = (SIFT_SIGMA.powi(2) - SIFT_INIT_SIGMA.powi(2)).sqrt();
        gaussian_blur(input_img, sig_diff)
    } else {
        input_img.clone()
    };

    // Determine number of octaves based on image size
    let min_dim = input_img.width.min(input_img.height);
    let num_octaves = (min_dim as f32).log2().floor() as usize - 2;

    for oct_idx in 0..num_octaves {
        // --- Build Pyramid for this Octave ---
        let mut gaussians = Vec::new();
        let mut dogs = Vec::new();

        // Prepare sigmas: sigma, k*sigma, k^2*sigma...
        // We need S+3 images
        let mut sigmas = Vec::new();
        // The first image is already at SIFT_SIGMA * 2^oct
        sigmas.push(SIFT_SIGMA);
        for i in 1..(NUM_SCALES + 3) {
            let prev_sig = SIFT_SIGMA * k.powi((i - 1) as i32);
            let target_sig = SIFT_SIGMA * k.powi(i as i32);
            // Delta sigma to convolve to get from prev to target
            sigmas.push((target_sig.powi(2) - prev_sig.powi(2)).sqrt());
        }

        // Generate Gaussian Stack
        gaussians.push(current_img.clone());
        for i in 1..sigmas.len() {
            // Incremental blur is faster than blurring from base every time
            let next_img = gaussian_blur(&gaussians[i - 1], sigmas[i]);
            gaussians.push(next_img);
        }

        // Generate DoG Stack
        for i in 0..(gaussians.len() - 1) {
            dogs.push(subtract_images(&gaussians[i + 1], &gaussians[i]));
        }

        // --- Find Extrema ---
        // S scales: indices 1 to S
        for s in 1..=NUM_SCALES {
            let dog_prev = &dogs[s - 1];
            let dog_curr = &dogs[s];
            let dog_next = &dogs[s + 1];

            for y in 1..(dog_curr.height - 1) {
                for x in 1..(dog_curr.width - 1) {
                    let val = dog_curr.get_clamped(x as isize, y as isize);

                    // Pre-check contrast
                    if val.abs() < 0.8 * CONTRAST_THRESH / NUM_SCALES as f32 {
                        continue;
                    }

                    if is_extremum(x, y, val, dog_prev, dog_curr, dog_next) {
                        // --- Refinement & Orientation & Descriptor ---
                        if let Some(kp) = process_candidate(x, y, s, oct_idx, &dogs, &gaussians) {
                            keypoints.push(kp);
                        }
                    }
                }
            }
        }

        // --- Prepare for next octave ---
        // Downsample the image from the stack that corresponds to 2*sigma
        // In the stack, that is index NUM_SCALES
        let base_for_next = &gaussians[NUM_SCALES];
        current_img = base_for_next.half_sample();
    }

    keypoints
}

fn is_extremum(x: usize, y: usize, val: f32, prev: &Image, curr: &Image, next: &Image) -> bool {
    let check = |img: &Image, _v: f32| {
        for dy in -1..=1 {
            for dx in -1..=1 {
                // Skip center pixel check in current image
                if std::ptr::eq(img, curr) && dx == 0 && dy == 0 {
                    continue;
                }
                let neighbor = img.get_clamped(x as isize + dx, y as isize + dy);
                if val > 0.0 {
                    if neighbor >= val {
                        return false;
                    }
                } else if neighbor <= val {
                    return false;
                }
            }
        }
        true
    };

    check(prev, val) && check(curr, val) && check(next, val)
}

fn process_candidate(
    r_init: usize,
    c_init: usize,
    s_init: usize,
    octave: usize,
    dogs: &[Image],
    gaussians: &[Image],
) -> Option<Keypoint> {
    let mut r = r_init as isize;
    let mut c = c_init as isize;
    let mut s = s_init as isize;

    // 1. Localization (Iterative Newton-Raphson)
    let mut final_offset = (0.0, 0.0, 0.0);
    let mut converged = false;

    for _ in 0..MAX_INTERP_STEPS {
        // Bounds check
        if r < 1 || r as usize >= dogs[0].height - 1 || c < 1 || c as usize >= dogs[0].width - 1 {
            return None;
        }

        // Calculate Gradient (dx, dy, ds) and Hessian (3x3)
        // Accessing DoG at (c, r, s)
        let img = &dogs[s as usize];
        let img_prev = &dogs[(s - 1) as usize];
        let img_next = &dogs[(s + 1) as usize];

        let val = img.get_clamped(c, r);

        // Finite differences (0.5 scale factor)
        let dx = (img.get_clamped(c + 1, r) - img.get_clamped(c - 1, r)) * 0.5;
        let dy = (img.get_clamped(c, r + 1) - img.get_clamped(c, r - 1)) * 0.5;
        let ds = (img_next.get_clamped(c, r) - img_prev.get_clamped(c, r)) * 0.5;

        let dxx = img.get_clamped(c + 1, r) + img.get_clamped(c - 1, r) - 2.0 * val;
        let dyy = img.get_clamped(c, r + 1) + img.get_clamped(c, r - 1) - 2.0 * val;
        let dss = img_next.get_clamped(c, r) + img_prev.get_clamped(c, r) - 2.0 * val;

        let dxy = (img.get_clamped(c + 1, r + 1)
            - img.get_clamped(c - 1, r + 1)
            - img.get_clamped(c + 1, r - 1)
            + img.get_clamped(c - 1, r - 1))
            * 0.25;
        let dxs = (img_next.get_clamped(c + 1, r)
            - img_next.get_clamped(c - 1, r)
            - img_prev.get_clamped(c + 1, r)
            + img_prev.get_clamped(c - 1, r))
            * 0.25;
        let dys = (img_next.get_clamped(c, r + 1)
            - img_next.get_clamped(c, r - 1)
            - img_prev.get_clamped(c, r + 1)
            + img_prev.get_clamped(c, r - 1))
            * 0.25;

        // Solve H * x = -g. Inverting 3x3 symmetric matrix manually for speed/no-deps
        // Det = A(EI - FH) - B(DI - FG) + C(DH - EG)
        // H = [[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]]
        let det = dxx * (dyy * dss - dys * dys) - dxy * (dxy * dss - dys * dxs)
            + dxs * (dxy * dys - dyy * dxs);

        if det.abs() < 1e-10 {
            return None;
        } // Singular

        // Inverse elements (scaled by det)
        let inv_00 = dyy * dss - dys * dys;
        let inv_01 = dxs * dys - dxy * dss;
        let inv_02 = dxy * dys - dyy * dxs;
        let inv_11 = dxx * dss - dxs * dxs;
        let inv_12 = dxy * dxs - dxx * dys;
        let inv_22 = dxx * dyy - dxy * dxy;
        // Symmetric
        let inv_10 = inv_01;
        let inv_20 = inv_02;
        let inv_21 = inv_12;

        let off_x = -(inv_00 * dx + inv_01 * dy + inv_02 * ds) / det;
        let off_y = -(inv_10 * dx + inv_11 * dy + inv_12 * ds) / det;
        let off_s = -(inv_20 * dx + inv_21 * dy + inv_22 * ds) / det;

        // Update if offset is large
        if off_x.abs() < 0.5 && off_y.abs() < 0.5 && off_s.abs() < 0.5 {
            final_offset = (off_x, off_y, off_s);
            converged = true;
            break;
        }

        // Move cursor
        c = (c as f32 + off_x.round()) as isize;
        r = (r as f32 + off_y.round()) as isize;
        s = (s as f32 + off_s.round()) as isize;

        if s < 1 || s > NUM_SCALES as isize {
            return None;
        }
    }

    if !converged {
        return None;
    }

    // 2. Evaluate Function Value at Extremum
    // D_hat = D + 0.5 * Grad^T * Offset
    let img = &dogs[s as usize];
    let img_prev = &dogs[(s - 1) as usize];
    let img_next = &dogs[(s + 1) as usize];
    let val = img.get_clamped(c, r);
    // Recompute gradients at new location (c,r,s) for exact value
    let dx = (img.get_clamped(c + 1, r) - img.get_clamped(c - 1, r)) * 0.5;
    let dy = (img.get_clamped(c, r + 1) - img.get_clamped(c, r - 1)) * 0.5;
    let ds = (img_next.get_clamped(c, r) - img_prev.get_clamped(c, r)) * 0.5;

    let response = val + 0.5 * (dx * final_offset.0 + dy * final_offset.1 + ds * final_offset.2);

    // 3. Contrast Check
    if response.abs() < CONTRAST_THRESH / NUM_SCALES as f32 {
        return None;
    }

    // 4. Edge Response Check (Principal Curvatures of Hessian 2x2)
    let dxx = img.get_clamped(c + 1, r) + img.get_clamped(c - 1, r) - 2.0 * val;
    let dyy = img.get_clamped(c, r + 1) + img.get_clamped(c, r - 1) - 2.0 * val;
    let dxy = (img.get_clamped(c + 1, r + 1)
        - img.get_clamped(c - 1, r + 1)
        - img.get_clamped(c + 1, r - 1)
        + img.get_clamped(c - 1, r - 1))
        * 0.25;

    let tr_h = dxx + dyy;
    let det_h = dxx * dyy - dxy * dxy;

    if det_h <= 0.0 {
        return None;
    }
    let ratio_check = (tr_h * tr_h) / det_h;
    let r_thresh = (EDGE_THRESH + 1.0).powi(2) / EDGE_THRESH;

    if ratio_check >= r_thresh {
        return None;
    }

    // Keypoint is valid. Compute Absolute Coordinates.
    // 2^octave * (coordinate + offset)
    let scale_mult = 2.0_f32.powi(octave as i32);
    let abs_x = (c as f32 + final_offset.0) * scale_mult;
    let abs_y = (r as f32 + final_offset.1) * scale_mult;

    // Calculate absolute sigma
    let k = 2.0_f32.powf(1.0 / NUM_SCALES as f32);
    let abs_sigma = SIFT_SIGMA * k.powf(s as f32 + final_offset.2) * scale_mult;

    // 5. Orientation Assignment
    // We use the Gaussian image at scale `s` closest to the keypoint
    let gauss_img = &gaussians[s as usize];
    let orient_sigma = 1.5 * (abs_sigma / scale_mult); // Local sigma
    let orientations = compute_orientations(gauss_img, c, r, orient_sigma);

    // Return the primary orientation (for simplicity, only returning first)
    // Real SIFT splits into multiple keypoints if multiple strong orientations exist
    if let Some(&major_angle) = orientations.first() {
        // 6. Descriptor Generation
        let descriptor = compute_descriptor(
            gauss_img,
            c as f32 + final_offset.0,
            r as f32 + final_offset.1,
            major_angle,
            abs_sigma / scale_mult,
        );

        Some(Keypoint {
            x: abs_x,
            y: abs_y,
            sigma: abs_sigma,
            scale_idx: s as usize,
            octave,
            response,
            angle: major_angle,
            descriptor,
        })
    } else {
        None
    }
}

fn compute_orientations(img: &Image, c: isize, r: isize, sigma: f32) -> Vec<f32> {
    let mut hist = vec![0.0; ORI_HIST_BINS];
    let rad = (3.0 * sigma).ceil() as isize;
    let sigma2_inv = 1.0 / (2.0 * sigma * sigma);
    let len_factor = ORI_HIST_BINS as f32 / (2.0 * PI);

    for ry in -rad..=rad {
        for rx in -rad..=rad {
            let dist_sq = (rx * rx + ry * ry) as f32;
            if dist_sq > (rad as f32 * rad as f32) {
                continue;
            }

            let y = r + ry;
            let x = c + rx;
            if y < 1 || y >= (img.height - 1) as isize || x < 1 || x >= (img.width - 1) as isize {
                continue;
            }

            let (mag, ori) = img.get_gradient(x as usize, y as usize);
            let weight = (-dist_sq * sigma2_inv).exp();

            // Map -PI..PI to 0..36
            let mut bin_idx = ((ori + PI) * len_factor) as usize;
            if bin_idx >= ORI_HIST_BINS {
                bin_idx = 0;
            }
            hist[bin_idx] += mag * weight;
        }
    }

    // Smooth Histogram (simple 3-tap)
    let mut smooth_hist = hist.clone();
    for i in 0..ORI_HIST_BINS {
        let prev = hist[(i + ORI_HIST_BINS - 1) % ORI_HIST_BINS];
        let next = hist[(i + 1) % ORI_HIST_BINS];
        smooth_hist[i] = 0.25 * prev + 0.5 * hist[i] + 0.25 * next;
    }

    // Find peaks (simple max) - In real SIFT, also take peaks > 80% of max
    let mut max_val = 0.0;
    let mut peak_bin = 0;
    for (i, &val) in smooth_hist.iter().enumerate() {
        if val > max_val {
            max_val = val;
            peak_bin = i;
        }
    }

    // Parabolic interpolation for peak
    let prev = smooth_hist[(peak_bin + ORI_HIST_BINS - 1) % ORI_HIST_BINS];
    let next = smooth_hist[(peak_bin + 1) % ORI_HIST_BINS];
    let curr = smooth_hist[peak_bin];

    let diff = 0.5 * (prev - next) / (prev - 2.0 * curr + next);
    let exact_bin = peak_bin as f32 + diff;
    let angle = exact_bin / len_factor - PI;

    vec![angle]
}

fn compute_descriptor(img: &Image, kpx: f32, kpy: f32, angle: f32, sigma: f32) -> Vec<f32> {
    // 128 elements (4x4x8)
    let mut descriptor = vec![0.0; DESC_WIDTH * DESC_WIDTH * DESC_HIST_BINS];

    let hist_width = 3.0 * sigma;
    let radius = (hist_width * (2.0_f32).sqrt() * (DESC_WIDTH as f32 + 1.0) * 0.5).ceil() as isize;

    let cos_t = (-angle).cos();
    let sin_t = (-angle).sin();

    let rows = img.height as isize;
    let cols = img.width as isize;

    // Iterate over square window around keypoint
    for ry in -radius..=radius {
        for rx in -radius..=radius {
            // Rotate coordinate to align with keypoint orientation
            let rot_x = (rx as f32 * cos_t - ry as f32 * sin_t) / hist_width;
            let rot_y = (rx as f32 * sin_t + ry as f32 * cos_t) / hist_width;

            let r_bin = rot_y + (DESC_WIDTH as f32 / 2.0) - 0.5;
            let c_bin = rot_x + (DESC_WIDTH as f32 / 2.0) - 0.5;

            // Check if inside the descriptor window (roughly -0.5 to 3.5 for 4 bins)
            if r_bin > -1.0
                && r_bin < DESC_WIDTH as f32
                && c_bin > -1.0
                && c_bin < DESC_WIDTH as f32
            {
                let y = (kpy + ry as f32).round() as isize;
                let x = (kpx + rx as f32).round() as isize;

                if y > 0 && y < rows - 1 && x > 0 && x < cols - 1 {
                    let (mag, ori) = img.get_gradient(x as usize, y as usize);

                    // Rotate gradient orientation
                    let mut grad_rot = ori - angle;
                    while grad_rot < 0.0 {
                        grad_rot += 2.0 * PI;
                    }
                    while grad_rot >= 2.0 * PI {
                        grad_rot -= 2.0 * PI;
                    }

                    let o_bin = grad_rot * (DESC_HIST_BINS as f32 / (2.0 * PI));
                    let weight = (-(rot_x * rot_x + rot_y * rot_y)
                        / (0.5 * DESC_WIDTH as f32 * DESC_WIDTH as f32))
                        .exp();

                    // Trilinear interpolation into descriptor bins
                    distribute_descriptor_sample(
                        &mut descriptor,
                        c_bin,
                        r_bin,
                        o_bin,
                        mag * weight,
                    );
                }
            }
        }
    }

    // Normalize, Clamp, Normalize
    normalize_descriptor(&mut descriptor);
    clamp_descriptor(&mut descriptor, 0.2);
    normalize_descriptor(&mut descriptor);

    descriptor
}

fn distribute_descriptor_sample(desc: &mut [f32], c: f32, r: f32, o: f32, mag: f32) {
    let c0 = c.floor() as isize;
    let r0 = r.floor() as isize;
    let o0 = o.floor() as isize;

    let dc = c - c0 as f32;
    let dr = r - r0 as f32;
    let do_ = o - o0 as f32;

    for i in 0..=1 {
        let ci = c0 + i;
        if ci < 0 || ci >= DESC_WIDTH as isize {
            continue;
        }
        let wc = if i == 0 { 1.0 - dc } else { dc };

        for j in 0..=1 {
            let rj = r0 + j;
            if rj < 0 || rj >= DESC_WIDTH as isize {
                continue;
            }
            let wr = if j == 0 { 1.0 - dr } else { dr };

            for k in 0..=1 {
                let ok = (o0 + k) % DESC_HIST_BINS as isize; // orientation wraps
                let wo = if k == 0 { 1.0 - do_ } else { do_ };

                let idx = ((rj * DESC_WIDTH as isize + ci) * DESC_HIST_BINS as isize + ok) as usize;
                desc[idx] += mag * wc * wr * wo;
            }
        }
    }
}

fn normalize_descriptor(desc: &mut [f32]) {
    let sum_sq: f32 = desc.iter().map(|x| x * x).sum();
    if sum_sq > 0.0 {
        let norm_factor = 1.0 / sum_sq.sqrt();
        desc.iter_mut().for_each(|x| *x *= norm_factor);
    }
}

fn clamp_descriptor(desc: &mut [f32], thresh: f32) {
    desc.iter_mut().for_each(|x| {
        if *x > thresh {
            *x = thresh;
        }
    });
}

// --- IO & MAIN ---

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    fs::create_dir_all(&args.output_dir)?;

    for entry in fs::read_dir(&args.input_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }

        println!("Processing: {:?}", path.file_name().unwrap());

        let img = match Image::from_file(&path) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("Err loading {:?}: {}", path, e);
                continue;
            }
        };

        let keypoints = detect_sift_keypoints(&img);

        let out_name = path.file_stem().unwrap().to_string_lossy().to_string() + ".json";
        let out_path = args.output_dir.join(out_name);

        let f = fs::File::create(out_path)?;
        serde_json::to_writer_pretty(f, &keypoints)?;

        println!("  -> Found {} keypoints", keypoints.len());
    }

    Ok(())
}
