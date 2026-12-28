use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, Rgba, RgbaImage};
use parking_lot::Mutex;

use crate::photos::is_safe_filename;
use crate::rarities::{is_online_file, online_files};
use crate::store::Store;
use crate::yugipedia::{Offline, Yugipedia};

const IMAGE_SIZES: &[(&str, &str, Option<u32>, f32)] = &[
    ("thumb", "thumbs", Some(240), 82.0),
    ("large", "large700", Some(700), 88.0),
    ("mid", "mid400", Some(400), 86.0),
    ("zoom", "zoom", None, 90.0),
];

fn size_spec(size: &str) -> Option<(&'static str, Option<u32>, f32)> {
    IMAGE_SIZES
        .iter()
        .find(|&&(key, _, _, _)| key == size)
        .map(|&(_, folder, width, quality)| (folder, width, quality))
}

pub fn cut_out(img: &DynamicImage, tolerance: i32, margin: f64) -> DynamicImage {
    let mut rgba: RgbaImage = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return img.clone();
    }
    let min_alpha = rgba.pixels().map(|p| p[3]).min().unwrap_or(255);
    if min_alpha >= 250 {
        let mut visited = vec![false; (w * h) as usize];
        let mut queue = VecDeque::new();
        for (cx, cy) in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)] {
            let idx = (cy * w + cx) as usize;
            if visited[idx] {
                continue;
            }
            let seed = *rgba.get_pixel(cx, cy);
            visited[idx] = true;
            queue.push_back((cx, cy));
            while let Some((x, y)) = queue.pop_front() {
                for (nx, ny) in [
                    (x.wrapping_sub(1), y),
                    (x + 1, y),
                    (x, y.wrapping_sub(1)),
                    (x, y + 1),
                ] {
                    if nx < w && ny < h {
                        let nidx = (ny * w + nx) as usize;
                        if !visited[nidx] {
                            let p = rgba.get_pixel(nx, ny);
                            let diff = (p[0] as i32 - seed[0] as i32).abs()
                                + (p[1] as i32 - seed[1] as i32).abs()
                                + (p[2] as i32 - seed[2] as i32).abs();
                            if diff <= tolerance * 3 {
                                visited[nidx] = true;
                                queue.push_back((nx, ny));
                            }
                        }
                    }
                }
            }
        }
        if visited.iter().all(|&v| v) {
            return img.clone();
        }
        for (idx, &bg) in visited.iter().enumerate() {
            if bg {
                let x = (idx as u32) % w;
                let y = (idx as u32) / w;
                let p = *rgba.get_pixel(x, y);
                rgba.put_pixel(x, y, Rgba([p[0], p[1], p[2], 0]));
            }
        }
    }
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    for y in 0..h {
        for x in 0..w {
            if rgba.get_pixel(x, y)[3] > 16 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return img.clone();
    }
    let pad = ((x1 - x0).max(y1 - y0) as f64 * margin).round() as u32;
    let cx0 = x0.saturating_sub(pad);
    let cy0 = y0.saturating_sub(pad);
    let cx1 = (x1 + pad).min(w);
    let cy1 = (y1 + pad).min(h);
    DynamicImage::ImageRgba8(image::imageops::crop_imm(&rgba, cx0, cy0, cx1 - cx0, cy1 - cy0).to_image())
}

fn encode_webp_any(img: &DynamicImage, quality: f32) -> Vec<u8> {
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        webp::Encoder::from_rgba(&rgba, rgba.width(), rgba.height())
            .encode(quality)
            .to_vec()
    } else {
        let rgb = img.to_rgb8();
        webp::Encoder::from_rgb(&rgb, rgb.width(), rgb.height())
            .encode(quality)
            .to_vec()
    }
}

pub struct ImageCache {
    pub root: PathBuf,
    pub full: PathBuf,
    store: Arc<Store>,
    wiki: Arc<Yugipedia>,
    locks: Vec<Mutex<()>>,
    online_urls: Mutex<HashMap<String, String>>,
}

impl ImageCache {
    pub fn new(root: PathBuf, store: Arc<Store>, wiki: Arc<Yugipedia>) -> Self {
        let full = root.join("images");
        let _ = std::fs::create_dir_all(&full);
        for &(_, folder, _, _) in IMAGE_SIZES {
            let _ = std::fs::create_dir_all(root.join(folder));
        }
        Self {
            root,
            full,
            store,
            wiki,
            locks: (0..64).map(|_| Mutex::new(())).collect(),
            online_urls: Mutex::new(HashMap::new()),
        }
    }

    fn lock_for(&self, filename: &str) -> &Mutex<()> {
        let mut h = DefaultHasher::new();
        filename.hash(&mut h);
        &self.locks[(h.finish() as usize) & 63]
    }

    fn online_url(&self, filename: &str, background: bool) -> Result<Option<String>, Offline> {
        {
            let map = self.online_urls.lock();
            if let Some(u) = map.get(filename) {
                return Ok(Some(u.clone()));
            }
        }
        let missing: Vec<String> = {
            let map = self.online_urls.lock();
            online_files()
                .into_iter()
                .filter(|f| !map.contains_key(f) && !self.full.join(f).exists())
                .collect()
        };
        let to_fetch = if missing.is_empty() {
            vec![filename.to_string()]
        } else {
            missing
        };
        let fetched = self.wiki.file_urls(&to_fetch, background)?;
        let mut map = self.online_urls.lock();
        map.extend(fetched);
        Ok(map.get(filename).cloned())
    }

    fn small_path(&self, filename: &str, size: &str, cover: bool) -> PathBuf {
        let (folder, _, _) = size_spec(size).unwrap();
        let stem = Path::new(filename)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(filename);
        let ext = if cover { ".cutout.webp" } else { ".webp" };
        self.root.join(folder).join(format!("{stem}{ext}"))
    }

    pub fn has(&self, filename: &str, size: &str) -> bool {
        if size_spec(size).is_some() {
            self.small_path(filename, size, false).exists()
        } else {
            self.full.join(filename).exists()
        }
    }

    fn ensure_full(&self, filename: &str, background: bool) -> Result<Option<PathBuf>, Offline> {
        if !is_safe_filename(filename) {
            return Ok(None);
        }
        let full = self.full.join(filename);
        if full.exists() {
            return Ok(Some(full));
        }
        let _g = self.lock_for(filename).lock();
        if full.exists() {
            return Ok(Some(full));
        }
        let mut url = self.store.image_url(filename);
        if url.is_none() && is_online_file(filename) {
            url = self.online_url(filename, background)?;
        }
        let Some(u) = url else {
            return Ok(None);
        };
        let data = self.wiki.download(&u, background)?;
        let part = full.with_extension(format!(
            "{}.part",
            full.extension().and_then(|e| e.to_str()).unwrap_or("tmp")
        ));
        if std::fs::write(&part, &data).is_err() || std::fs::rename(&part, &full).is_err() {
            let _ = std::fs::remove_file(&part);
            return Ok(None);
        }
        Ok(Some(full))
    }

    fn save_size(src: &DynamicImage, small: &Path, width: Option<u32>, quality: f32, cover: bool) {
        let mut img = src.clone();
        if cover {
            if let Some(w) = width {
                let (iw, ih) = img.dimensions();
                if iw > 2 * w {
                    let nh = ((ih as f64) * ((2 * w) as f64) / (iw as f64)).round().max(1.0) as u32;
                    img = img.resize_exact(2 * w, nh, FilterType::Lanczos3);
                }
            }
            img = cut_out(&img, 28, 0.02);
        }
        if let Some(w) = width {
            let (iw, ih) = img.dimensions();
            if iw > w {
                let nh = ((ih as f64) * (w as f64) / (iw as f64)).round().max(1.0) as u32;
                img = img.resize_exact(w, nh, FilterType::Lanczos3);
            }
        }
        let bytes = encode_webp_any(&img, quality);
        let part = small.with_extension("part");
        if std::fs::write(&part, &bytes).is_ok() {
            let _ = std::fs::rename(&part, small);
        }
    }

    fn make_sizes(&self, filename: &str, full: &Path, sizes: &[&str]) -> Vec<PathBuf> {
        let targets: Vec<(PathBuf, Option<u32>, f32, bool)> = sizes
            .iter()
            .filter_map(|&sz| {
                let (_, width, quality) = size_spec(sz)?;
                let cover = sz == "thumb" && self.store.is_cover(filename);
                Some((self.small_path(filename, sz, cover), width, quality, cover))
            })
            .collect();
        if !targets.iter().all(|(p, ..)| p.exists()) {
            let _g = self.lock_for(filename).lock();
            let missing: Vec<_> = targets.iter().filter(|(p, ..)| !p.exists()).collect();
            if !missing.is_empty() {
                if let Ok(src) = image::open(full) {
                    for (small, width, quality, cover) in missing {
                        Self::save_size(&src, small, *width, *quality, *cover);
                    }
                }
            }
        }
        targets.into_iter().map(|(p, ..)| p).collect()
    }

    pub fn prepare(&self, filename: &str, background: bool) -> Result<(), Offline> {
        if let Some(full) = self.ensure_full(filename, background)? {
            self.make_sizes(filename, &full, &["thumb", "large"]);
        }
        Ok(())
    }

    pub fn path(&self, filename: &str, size: &str, background: bool) -> Result<Option<PathBuf>, Offline> {
        if !is_safe_filename(filename) {
            return Ok(None);
        }
        if size_spec(size).is_some() {
            let cover = size == "thumb" && self.store.is_cover(filename);
            let small = self.small_path(filename, size, cover);
            if small.exists() {
                return Ok(Some(small));
            }
        }
        let Some(full) = self.ensure_full(filename, background)? else {
            return Ok(None);
        };
        if size_spec(size).is_none() {
            return Ok(Some(full));
        }
        Ok(self.make_sizes(filename, &full, &[size]).into_iter().next())
    }
}
