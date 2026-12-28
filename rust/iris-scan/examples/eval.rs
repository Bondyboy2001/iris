//! Scores the quick scan on the binder's own photos: how many it answers, how many are right, and how long it takes.
//!
//!     cargo run --release --example eval -- ~/iris-train/live ../../models/cardcrop-web.onnx [held-out.txt]
//!
//! "held-out" is a file of copy ids, one a line, to score only those: the cards tools/train_crop_web.py never trained on.
use std::collections::HashSet;
use std::path::Path;
use std::time::{Duration, Instant};

use image::{Rgba, RgbaImage, imageops};
use iris_scan::{FIND_SIZE, Limits, Scanner, letterbox, model};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (data, find) = (Path::new(&args[0]), &args[1]);
    let only: Option<HashSet<i64>> =
        args.get(2).map(|list| std::fs::read_to_string(list).unwrap().lines().map(|id| id.parse().unwrap()).collect());
    let load = |path: &str| model(std::fs::read(path).unwrap()).unwrap();
    let models = concat!(env!("CARGO_MANIFEST_DIR"), "/../../models");
    // As numread.json and edition.json.
    let limits = Limits { sure: -0.014, gap: 2.0, first: 0.9681, unlimited: 0.0353, temperature: 0.66 };
    let scanner =
        Scanner::new(load(find), load(&format!("{models}/numread.onnx")), load(&format!("{models}/edition.onnx")), limits);

    let db = rusqlite::Connection::open_with_flags(data.join("iris.db"), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    let mut query = db.prepare("SELECT id, number, edition, front_photo FROM copies WHERE front_photo IS NOT NULL").unwrap();
    let copies = query
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)))
        .unwrap()
        .map(|row: rusqlite::Result<(i64, String, String, String)>| row.unwrap());
    let (mut photos, mut found, mut right, mut wrong) = (0, 0, 0, Vec::new());
    let (mut edition_right, mut edition_wrong) = (0, 0);
    let mut spent = Duration::ZERO;
    for (id, number, edition, photo) in copies {
        if only.as_ref().is_some_and(|ids| !ids.contains(&id)) {
            continue;
        }
        let Ok(photo) = image::open(data.join("photos").join(photo)) else { continue };
        photos += 1;
        let photo = photo.to_rgba8();
        let (w, h) = (photo.width() as usize, photo.height() as usize);
        let (_, [x, y, nw, nh]) = letterbox(w, h);
        let small = imageops::resize(&photo, nw as u32, nh as u32, imageops::FilterType::Triangle);
        let mut square = RgbaImage::from_pixel(FIND_SIZE as u32, FIND_SIZE as u32, Rgba([114, 114, 114, 255]));
        imageops::replace(&mut square, &small, x as i64, y as i64);
        let start = Instant::now();
        let place = scanner.find(&square, w, h);
        spent += start.elapsed();
        let Some(place) = place else { continue };
        found += 1;
        let [x, y, w, h] = place.area.map(|side| side as u32);
        let pixels = imageops::crop_imm(&photo, x, y, w, h).to_image();
        let Some(read) = scanner.read(&place, &pixels, "") else { continue };
        if read.number.text == number {
            right += 1;
        } else {
            wrong.push(format!("{id}: {number} read as {}", read.number.text));
        }
        if let Some(first) = read.first_edition {
            if first == (edition == "first") { edition_right += 1 } else { edition_wrong += 1 }
        }
    }
    println!(
        "{photos} photos: {found} cards found, {right} numbers right, {} wrong; editions {edition_right} right, {edition_wrong} \
         wrong; {:.1} ms to find a card",
        wrong.len(),
        spent.as_secs_f64() * 1e3 / f64::from(photos)
    );
    wrong.iter().for_each(|line| println!("  {line}"));
}
