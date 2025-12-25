use clap::Parser;
use image::{ImageReader, Rgb, RgbImage};
use serde::Deserialize;
use std::error::Error;
use std::fs;
use std::path::{PathBuf};

/// Matches the JSON output from the main SIFT program.
#[derive(Debug, Deserialize)]
struct Keypoint {
    x: f32,
    y: f32,
    sigma: f32,
    angle: f32,
}

#[derive(Parser, Debug)]
#[command(name = "sift-viz", about = "Visualizes SIFT keypoints on images with high visibility.")]
struct Args {
    /// Directory containing original images.
    #[arg(long)]
    images_dir: PathBuf,
    /// Directory containing keypoint JSON files.
    #[arg(long)]
    json_dir: PathBuf,
    /// Output directory for visualized images.
    #[arg(long)]
    output_dir: PathBuf,
    /// Thickness of lines and circles in pixels.
    #[arg(long, default_value_t = 2)]
    thickness: i32,
}

trait Canvas {
    fn draw_pixel_safe(&mut self, x: i32, y: i32, color: Rgb<u8>);
    fn draw_brush(&mut self, x: i32, y: i32, color: Rgb<u8>, thickness: i32);
    fn draw_line_thick(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb<u8>, thickness: i32);
    fn draw_circle_thick(&mut self, xc: i32, yc: i32, r: i32, color: Rgb<u8>, thickness: i32);
    fn draw_crosshair(&mut self, x: i32, y: i32, size: i32, color: Rgb<u8>, thickness: i32);
}

impl Canvas for RgbImage {
    #[inline]
    fn draw_pixel_safe(&mut self, x: i32, y: i32, color: Rgb<u8>) {
        if x >= 0 && y >= 0 && x < self.width() as i32 && y < self.height() as i32 {
            self.put_pixel(x as u32, y as u32, color);
        }
    }

    /// Draws a square block of pixels centered at (x, y) to simulate brush thickness.
    #[inline]
    fn draw_brush(&mut self, x: i32, y: i32, color: Rgb<u8>, thickness: i32) {
        let offset = thickness / 2;
        for dy in -offset..=offset {
            for dx in -offset..=offset {
                self.draw_pixel_safe(x + dx, y + dy, color);
            }
        }
    }

    /// Modified Bresenham's Line Algorithm with Brush
    fn draw_line_thick(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgb<u8>, thickness: i32) {
        let dx = (x1 - x0).abs();
        let dy = -(y1 - y0).abs();
        let sx = if x0 < x1 { 1 } else { -1 };
        let sy = if y0 < y1 { 1 } else { -1 };
        let mut err = dx + dy;

        let mut x = x0;
        let mut y = y0;

        loop {
            self.draw_brush(x, y, color, thickness);
            if x == x1 && y == y1 { break; }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// Modified Midpoint Circle Algorithm with Brush
    fn draw_circle_thick(&mut self, xc: i32, yc: i32, r: i32, color: Rgb<u8>, thickness: i32) {
        let mut x = 0;
        let mut y = r;
        let mut d = 3 - 2 * r;

        self.draw_circle_octants_thick(xc, yc, x, y, color, thickness);
        while y >= x {
            x += 1;
            if d > 0 {
                y -= 1;
                d = d + 4 * (x - y) + 10;
            } else {
                d = d + 4 * x + 6;
            }
            self.draw_circle_octants_thick(xc, yc, x, y, color, thickness);
        }
    }
    
    fn draw_crosshair(&mut self, x: i32, y: i32, size: i32, color: Rgb<u8>, thickness: i32) {
        self.draw_line_thick(x - size, y, x + size, y, color, thickness);
        self.draw_line_thick(x, y - size, x, y + size, color, thickness);
    }
}

trait CircleHelper {
    fn draw_circle_octants_thick(&mut self, xc: i32, yc: i32, x: i32, y: i32, color: Rgb<u8>, thickness: i32);
}

impl CircleHelper for RgbImage {
    fn draw_circle_octants_thick(&mut self, xc: i32, yc: i32, x: i32, y: i32, color: Rgb<u8>, thickness: i32) {
        self.draw_brush(xc + x, yc + y, color, thickness);
        self.draw_brush(xc - x, yc + y, color, thickness);
        self.draw_brush(xc + x, yc - y, color, thickness);
        self.draw_brush(xc - x, yc - y, color, thickness);
        self.draw_brush(xc + y, yc + x, color, thickness);
        self.draw_brush(xc - y, yc + x, color, thickness);
        self.draw_brush(xc + y, yc - x, color, thickness);
        self.draw_brush(xc - y, yc - x, color, thickness);
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    fs::create_dir_all(&args.output_dir)?;

    // High contrast palette
    let color_circle = Rgb([255, 255, 0]); // Yellow
    let color_orient = Rgb([255, 0, 0]);   // Red
    let color_center = Rgb([0, 255, 255]); // Cyan

    for entry in fs::read_dir(&args.images_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() { continue; }

        let file_stem = match path.file_stem().and_then(|s| s.to_str()) {
            Some(s) => s,
            None => continue,
        };

        // 1. Locate corresponding JSON
        let json_path = args.json_dir.join(format!("{}.json", file_stem));
        if !json_path.exists() {
            eprintln!("No JSON found for image: {:?}", path);
            continue;
        }

        // 2. Load Data
        println!("Visualizing {}", file_stem);
        let img_dynamic = ImageReader::open(&path)?.with_guessed_format()?.decode()?;
        let mut canvas = img_dynamic.to_rgb8();

        let json_file = fs::File::open(&json_path)?;
        let keypoints: Vec<Keypoint> = serde_json::from_reader(json_file)?;

        // 3. Draw Keypoints
        for kp in keypoints {
            let cx = kp.x.round() as i32;
            let cy = kp.y.round() as i32;
            let r = (kp.sigma).round() as i32;

            // Draw Center Crosshair (Cyan)
            canvas.draw_crosshair(cx, cy, 3, color_center, args.thickness);

            // Draw Scale Circle (Yellow)
            // Use larger thickness for the main circle
            canvas.draw_circle_thick(cx, cy, r, color_circle, args.thickness);

            // Draw Orientation Vector (Red)
            let end_x = (kp.x + kp.sigma * kp.angle.cos()).round() as i32;
            let end_y = (kp.y + kp.sigma * kp.angle.sin()).round() as i32;
            canvas.draw_line_thick(cx, cy, end_x, end_y, color_orient, args.thickness);
        }

        // 4. Save
        let out_path = args.output_dir.join(format!("{}_viz.png", file_stem));
        canvas.save(&out_path)?;
    }

    Ok(())
}