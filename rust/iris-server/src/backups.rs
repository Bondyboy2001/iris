use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use chrono::{Local, NaiveDateTime};
use parking_lot::Mutex;
use regex::Regex;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;
use sha1::{Digest, Sha1};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipArchive, ZipWriter};

use crate::photos::{is_safe_filename, photo_path, PHOTOS_DIR};
use crate::store::{Store, DB_FILENAME};

pub const KEEP: usize = 10;
pub const MSG_NOT_A_BACKUP: &str = "That file isn't an Iris backup.";

#[derive(Debug, Clone, Serialize)]
pub struct BackupItem {
    pub name: String,
    pub saved_at: String,
    pub size: u64,
    pub copies: Option<i64>,
}

fn backup_name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^iris-backup-(\d{4}-\d{2}-\d{2}-\d{6})\.zip$").unwrap())
}

fn copies_in(db_path: &Path) -> Result<i64, String> {
    let con = Connection::open_with_flags(db_path, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .map_err(|_| MSG_NOT_A_BACKUP.to_string())?;
    con.query_row("SELECT COUNT(*) FROM copies", [], |r| r.get(0))
        .map_err(|_| MSG_NOT_A_BACKUP.to_string())
}

fn read_comment(path: &Path) -> serde_json::Value {
    let Ok(f) = File::open(path) else {
        return serde_json::json!({});
    };
    let Ok(archive) = ZipArchive::new(f) else {
        return serde_json::json!({});
    };
    serde_json::from_slice(archive.comment()).unwrap_or_else(|_| serde_json::json!({}))
}

fn photo_member_name(member: &str) -> Option<&str> {
    let (folder, name) = member.split_once('/')?;
    if folder != PHOTOS_DIR || !is_safe_filename(name) {
        return None;
    }
    Some(name)
}

fn unpack(source: &Path, into: &Path) -> Result<(), String> {
    let f = File::open(source).map_err(|_| MSG_NOT_A_BACKUP.to_string())?;
    let mut archive = ZipArchive::new(f).map_err(|_| MSG_NOT_A_BACKUP.to_string())?;
    {
        let mut db_entry = archive
            .by_name(DB_FILENAME)
            .map_err(|_| MSG_NOT_A_BACKUP.to_string())?;
        let mut out = File::create(into.join(DB_FILENAME)).map_err(|e| e.to_string())?;
        std::io::copy(&mut db_entry, &mut out).map_err(|e| e.to_string())?;
    }
    copies_in(&into.join(DB_FILENAME))?;
    let names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let entry = archive.by_index(i).ok()?;
            Some(entry.name().ok()?.into_owned())
        })
        .collect();
    for member in names {
        if let Some(name) = photo_member_name(&member) {
            let photos_dir = into.join(PHOTOS_DIR);
            let _ = std::fs::create_dir_all(&photos_dir);
            let mut entry = archive.by_name(&member).map_err(|e| e.to_string())?;
            let mut buf = Vec::new();
            entry.read_to_end(&mut buf).map_err(|e| e.to_string())?;
            std::fs::write(photos_dir.join(name), &buf).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

pub struct Backups {
    pub data: PathBuf,
    pub dir: PathBuf,
    store: Arc<Store>,
    lock: Mutex<()>,
}

impl Backups {
    pub fn new(data: PathBuf, store: Arc<Store>) -> Self {
        let dir = data.join("backups");
        let _ = std::fs::create_dir_all(&dir);
        Self {
            data,
            dir,
            store,
            lock: Mutex::new(()),
        }
    }

    fn photos(&self) -> Vec<PathBuf> {
        self.store
            .all_photos()
            .into_iter()
            .filter_map(|(_, _, name)| photo_path(&self.data, &name))
            .collect()
    }

    pub fn state(&self) -> String {
        let mut names: Vec<String> = self
            .store
            .all_photos()
            .into_iter()
            .map(|(_, _, n)| n)
            .collect();
        names.sort();
        let joined = names.join("|");
        let mut hasher = Sha1::new();
        hasher.update(joined.as_bytes());
        let h = hex::encode(hasher.finalize());
        format!("{}:{}", self.store.copies_state(), &h[..12])
    }

    pub fn write(&self, dest: &Path) -> Result<(), String> {
        let state = self.state();
        let part = dest.with_extension("part");
        let tmp = tempfile::Builder::new()
            .prefix("iris-backup-")
            .tempdir()
            .map_err(|e| e.to_string())?;
        let db = tmp.path().join(DB_FILENAME);
        self.store.backup(&db).map_err(|e| e.to_string())?;
        let copies = copies_in(&db)?;
        {
            let file = File::create(&part).map_err(|e| e.to_string())?;
            let mut zip = ZipWriter::new(file);
            let deflate = SimpleFileOptions::default().compression_method(CompressionMethod::Deflated);
            zip.start_file(DB_FILENAME, deflate).map_err(|e| e.to_string())?;
            let mut db_f = File::open(&db).map_err(|e| e.to_string())?;
            std::io::copy(&mut db_f, &mut zip).map_err(|e| e.to_string())?;

            let stored = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
            for photo in self.photos() {
                if let Some(fname) = photo.file_name().and_then(|s| s.to_str()) {
                    zip.start_file(format!("{PHOTOS_DIR}/{fname}"), stored)
                        .map_err(|e| e.to_string())?;
                    let mut pf = File::open(&photo).map_err(|e| e.to_string())?;
                    std::io::copy(&mut pf, &mut zip).map_err(|e| e.to_string())?;
                }
            }
            let comment = serde_json::json!({ "copies": copies, "state": state }).to_string();
            zip.set_comment(comment).map_err(|e| e.to_string())?;
            zip.finish().map_err(|e| e.to_string())?;
        }
        std::fs::rename(&part, dest).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn files(&self) -> Vec<PathBuf> {
        let re = backup_name_re();
        let mut out: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map_or(false, |n| re.is_match(n))
            })
            .collect();
        out.sort_by(|a, b| b.file_name().cmp(&a.file_name()));
        out
    }

    pub fn saved(&self) -> Vec<BackupItem> {
        let re = backup_name_re();
        self.files()
            .into_iter()
            .filter_map(|p| {
                let name = p.file_name()?.to_str()?.to_string();
                let cap = re.captures(&name)?;
                let dt = NaiveDateTime::parse_from_str(&cap[1], "%Y-%m-%d-%H%M%S").ok()?;
                let size = std::fs::metadata(&p).ok()?.len();
                let about = read_comment(&p);
                let copies = about.get("copies").and_then(|v| v.as_i64());
                Some(BackupItem {
                    name,
                    saved_at: dt.format("%Y-%m-%dT%H:%M").to_string(),
                    size,
                    copies,
                })
            })
            .collect()
    }

    pub fn path(&self, name: &str) -> Option<PathBuf> {
        if !backup_name_re().is_match(name) {
            return None;
        }
        let p = self.dir.join(name);
        if p.exists() { Some(p) } else { None }
    }

    pub fn save(&self, force: bool) -> Result<Option<PathBuf>, String> {
        let _g = self.lock.lock();
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("part") {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
        let files = self.files();
        if let Some(newest) = files.first() {
            let about = read_comment(newest);
            if !force && about.get("state").and_then(|v| v.as_str()) == Some(self.state().as_str())
            {
                return Ok(None);
            }
        }
        let now = Local::now();
        let day_prefix = format!("iris-backup-{}-", now.format("%Y-%m-%d"));
        let dest = self.dir.join(format!("iris-backup-{}.zip", now.format("%Y-%m-%d-%H%M%S")));
        self.write(&dest)?;
        if !force {
            for existing in self.files() {
                if existing != dest
                    && existing
                        .file_name()
                        .and_then(|s| s.to_str())
                        .map_or(false, |n| n.starts_with(&day_prefix))
                {
                    let _ = std::fs::remove_file(existing);
                }
            }
        }
        let all = self.files();
        for old in all.into_iter().skip(KEEP) {
            let _ = std::fs::remove_file(old);
        }
        Ok(Some(dest))
    }

    pub fn restore(&self, source: &Path) -> Result<i64, String> {
        let tmp = tempfile::Builder::new()
            .prefix("iris-restore-")
            .tempdir_in(&self.dir)
            .map_err(|e| e.to_string())?;
        unpack(source, tmp.path())?;
        let _ = self.save(true);
        self.store
            .restore(&tmp.path().join(DB_FILENAME))
            .map_err(|e| e.to_string())?;
        let unpacked_photos = tmp.path().join(PHOTOS_DIR);
        if unpacked_photos.is_dir() {
            let photos_dest = self.data.join(PHOTOS_DIR);
            let _ = std::fs::create_dir_all(&photos_dest);
            if let Ok(rd) = std::fs::read_dir(&unpacked_photos) {
                for entry in rd.flatten() {
                    let target = photos_dest.join(entry.file_name());
                    if !target.exists() {
                        let _ = std::fs::rename(entry.path(), target);
                    }
                }
            }
        }
        Ok(self.store.copy_count())
    }
}
