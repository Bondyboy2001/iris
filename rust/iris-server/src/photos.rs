use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use image::imageops::FilterType;
use image::metadata::Orientation;
use image::{DynamicImage, GenericImageView, ImageDecoder, ImageReader};
use parking_lot::Mutex;
use rand::Rng;

pub const PHOTOS_DIR: &str = "photos";
pub const ORIGINALS_DIR: &str = "originals";
pub const MAX_WIDTH: u32 = 1200;
pub const WEBP_QUALITY: f32 = 84.0;

const PHOTO_SIZES: &[(&str, u32, f32)] = &[
    ("thumb", 240, 82.0),
    ("large", 700, 88.0),
    ("mid", 400, 86.0),
];

pub fn photo_size_spec(size: &str) -> Option<(u32, f32)> {
    PHOTO_SIZES
        .iter()
        .find(|(name, _, _)| *name == size)
        .map(|&(_, w, q)| (w, q))
}

pub fn is_safe_filename(name: &str) -> bool {
    !name.is_empty() && !name.contains('/') && !name.contains('\\') && !name.starts_with('.')
}

fn lock_for(filename: &str) -> &'static Mutex<()> {
    static LOCKS: OnceLock<Vec<Mutex<()>>> = OnceLock::new();
    let locks = LOCKS.get_or_init(|| (0..64).map(|_| Mutex::new(())).collect());
    let mut h = DefaultHasher::new();
    filename.hash(&mut h);
    &locks[(h.finish() as usize) & 63]
}

fn random_hex(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    rand::rng().fill_bytes(&mut buf);
    hex::encode(buf)
}

fn write_atomic(dest: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let name = dest
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let part = dest.with_file_name(format!("{name}.{}.part", random_hex(4)));
    std::fs::write(&part, data)?;
    std::fs::rename(&part, dest)?;
    Ok(())
}

pub fn encode_webp(img: &DynamicImage, quality: f32) -> Vec<u8> {
    let rgb = img.to_rgb8();
    let enc = webp::Encoder::from_rgb(&rgb, rgb.width(), rgb.height());
    enc.encode(quality).to_vec()
}

pub fn decode_photo(data: &[u8]) -> Result<DynamicImage, String> {
    if data.is_empty() {
        return Err("Empty image upload.".to_string());
    }
    let unreadable = |_| "That file isn't a readable image.".to_string();
    let mut decoder = ImageReader::new(Cursor::new(data))
        .with_guessed_format()
        .map_err(|_| "That file isn't a readable image.".to_string())?
        .into_decoder()
        .map_err(unreadable)?;
    // A phone often saves a photo on its side with a note saying which way is up.
    let orientation = decoder.orientation().unwrap_or(Orientation::NoTransforms);
    let mut img = DynamicImage::from_decoder(decoder).map_err(unreadable)?;
    img.apply_orientation(orientation);
    Ok(DynamicImage::ImageRgb8(img.to_rgb8()))
}

pub fn photo_path(root: &Path, filename: &str) -> Option<PathBuf> {
    if !is_safe_filename(filename) {
        return None;
    }
    let target = root.join(PHOTOS_DIR).join(filename);
    if target.is_file() {
        Some(target)
    } else {
        None
    }
}

fn write_resized_webp(img: &DynamicImage, dest: &Path, width: u32, quality: f32) -> bool {
    let (iw, ih) = img.dimensions();
    if iw <= width {
        return false;
    }
    let nh = ((ih as f64) * (width as f64) / (iw as f64)).round().max(1.0) as u32;
    let resized = img.resize_exact(width, nh, FilterType::Triangle);
    let bytes = encode_webp(&resized, quality);
    write_atomic(dest, &bytes).is_ok()
}

pub fn prepare_photo_with_image(root: &Path, filename: &str, img: &DynamicImage) {
    let Some(path) = photo_path(root, filename) else {
        return;
    };
    let targets: Vec<(PathBuf, u32, f32)> = ["thumb", "large"]
        .into_iter()
        .filter_map(|sz| {
            let (w, q) = photo_size_spec(sz)?;
            Some((path.parent()?.join(sz).join(path.file_name()?), w, q))
        })
        .collect();
    let _g = lock_for(filename).lock();
    for (small, width, quality) in targets {
        if !small.is_file() {
            write_resized_webp(img, &small, width, quality);
        }
    }
}

#[allow(dead_code)]
pub fn prepare_photo(root: &Path, filename: &str) {
    let Some(path) = photo_path(root, filename) else {
        return;
    };
    let targets: Vec<(PathBuf, u32, f32)> = ["thumb", "large"]
        .into_iter()
        .filter_map(|sz| {
            let (w, q) = photo_size_spec(sz)?;
            Some((path.parent()?.join(sz).join(path.file_name()?), w, q))
        })
        .collect();
    let _g = lock_for(filename).lock();
    let missing: Vec<_> = targets.into_iter().filter(|(p, _, _)| !p.is_file()).collect();
    if missing.is_empty() {
        return;
    }
    let Ok(img) = image::open(&path) else {
        return;
    };
    for (small, width, quality) in missing {
        write_resized_webp(&img, &small, width, quality);
    }
}

pub fn sized_photo(root: &Path, filename: &str, size: Option<&str>) -> Option<PathBuf> {
    let path = photo_path(root, filename)?;
    let Some(sz) = size else {
        return Some(path);
    };
    let Some((width, quality)) = photo_size_spec(sz) else {
        return Some(path);
    };
    let small = path.parent()?.join(sz).join(path.file_name()?);
    if small.is_file() {
        return Some(small);
    }
    let _g = lock_for(filename).lock();
    if small.is_file() {
        return Some(small);
    }
    let Ok(img) = image::open(&path) else {
        return Some(path);
    };
    if write_resized_webp(&img, &small, width, quality) {
        Some(small)
    } else {
        Some(path)
    }
}

#[cfg(test)]
pub fn save_photo(
    root: &Path,
    copy_id: i64,
    side: &str,
    data: &[u8],
    cropped: Option<DynamicImage>,
    prepare: bool,
) -> Result<String, String> {
    save_photo_with_image(root, copy_id, side, data, cropped, prepare).map(|(name, _)| name)
}

pub fn save_photo_with_image(
    root: &Path,
    copy_id: i64,
    side: &str,
    data: &[u8],
    cropped: Option<DynamicImage>,
    prepare: bool,
) -> Result<(String, DynamicImage), String> {
    if !matches!(side, "front" | "back") {
        return Err(format!("Unknown photo side: {side}"));
    }
    if data.is_empty() {
        return Err("Empty image upload.".to_string());
    }
    let mut img = match cropped {
        Some(c) => c,
        None => decode_photo(data)?,
    };
    let (iw, ih) = img.dimensions();
    if iw > MAX_WIDTH {
        let nh = ((ih as f64) * (MAX_WIDTH as f64) / (iw as f64)).round().max(1.0) as u32;
        img = img.resize_exact(MAX_WIDTH, nh, FilterType::Triangle);
    }
    let filename = format!("{copy_id}-{side}-{}.webp", random_hex(4));
    let orig_path = root.join(PHOTOS_DIR).join(ORIGINALS_DIR).join(&filename);
    write_atomic(&orig_path, data).map_err(|e| e.to_string())?;
    let webp_bytes = encode_webp(&img, WEBP_QUALITY);
    let out_path = root.join(PHOTOS_DIR).join(&filename);
    write_atomic(&out_path, &webp_bytes).map_err(|e| e.to_string())?;
    if prepare {
        prepare_photo_with_image(root, &filename, &img);
    }
    Ok((filename, img))
}

pub fn remove_photo(root: &Path, filename: Option<&str>) {
    let Some(name) = filename else {
        return;
    };
    let Some(target) = photo_path(root, name) else {
        return;
    };
    let _ = std::fs::remove_file(&target);
    if let Some(parent) = target.parent() {
        let _ = std::fs::remove_file(parent.join(ORIGINALS_DIR).join(name));
        for &(folder, _, _) in PHOTO_SIZES {
            let _ = std::fs::remove_file(parent.join(folder).join(name));
        }
    }
}
