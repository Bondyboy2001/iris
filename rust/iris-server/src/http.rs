use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::body::Body;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::Response;
use bytes::Bytes;
use flate2::write::GzEncoder;
use flate2::Compression;
use parking_lot::Mutex;
use sha2::{Digest, Sha256};

pub const CLIENT_MODELS: &[&str] = &[
    "cardcrop-web.onnx",
    "numread.onnx",
    "numread.json",
    "edition.onnx",
    "edition.json",
];

const DEV_WEB_SKIP: &[&str] = &[
    "node_modules",
    "package.json",
    "bun.lock",
    "tsconfig.json",
    "openapi.json",
    "api-types.d.ts",
];

pub struct Bodies {
    pub plain: Bytes,
    gzipped: Mutex<Option<Bytes>>,
    brotli: Mutex<Option<Bytes>>,
}

impl Bodies {
    pub fn new(plain: Vec<u8>) -> Arc<Self> {
        Arc::new(Self {
            plain: Bytes::from(plain),
            gzipped: Mutex::new(None),
            brotli: Mutex::new(None),
        })
    }

    pub fn use_prebuilt_brotli(&self, path: &Path) {
        let mut b = self.brotli.lock();
        if b.is_none() {
            let mut name = path.as_os_str().to_owned();
            name.push(".br");
            *b = std::fs::read(name).ok().map(Bytes::from);
        }
    }

    pub fn get_gzip(&self) -> Bytes {
        let mut g = self.gzipped.lock();
        if let Some(ref data) = *g {
            return data.clone();
        }
        let mut enc = GzEncoder::new(Vec::new(), Compression::new(6));
        enc.write_all(&self.plain).unwrap();
        let out = Bytes::from(enc.finish().unwrap());
        *g = Some(out.clone());
        out
    }

    pub fn get_brotli(&self) -> Bytes {
        let mut b = self.brotli.lock();
        if let Some(ref data) = *b {
            return data.clone();
        }
        let mut out = Vec::new();
        {
            let mut enc = brotli::CompressorWriter::new(&mut out, 4096, 5, 22);
            enc.write_all(&self.plain).unwrap();
        }
        let out = Bytes::from(out);
        *b = Some(out.clone());
        out
    }
}

pub fn mtime_ns(meta: &std::fs::Metadata) -> i128 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        (meta.mtime() as i128) * 1_000_000_000 + (meta.mtime_nsec() as i128)
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        0i128
    }
}

fn walk_web(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut dirs = Vec::new();
    let mut files = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') || DEV_WEB_SKIP.contains(&name.as_str()) {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            dirs.push((name, path));
        } else {
            files.push((name, path));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, f) in files {
        out.push(f);
    }
    for (_, d) in dirs {
        walk_web(&d, out);
    }
}

pub fn page_version(web_dir: &Path) -> String {
    let mut files = Vec::new();
    walk_web(web_dir, &mut files);
    let mut hasher = Sha256::new();
    for f in files {
        let rel = f
            .strip_prefix(web_dir)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        hasher.update(rel.as_bytes());
        hasher.update([0u8]);
        if let Ok(bytes) = std::fs::read(&f) {
            hasher.update(&bytes);
        }
    }
    hex::encode(hasher.finalize())[..12].to_string()
}

pub fn models_version(models_dir: &Path) -> String {
    let mut names = CLIENT_MODELS.to_vec();
    names.sort();
    let mut hasher = Sha256::new();
    for name in names {
        let p = models_dir.join(name);
        if let Ok(meta) = std::fs::metadata(&p) {
            if meta.is_file() {
                hasher.update(format!("{name}:{}:{}\0", meta.len(), mtime_ns(&meta)).as_bytes());
            }
        }
    }
    hex::encode(hasher.finalize())[..12].to_string()
}

pub fn versioned_page(web_dir: &Path, version: &str, models_ver: &str) -> (Vec<u8>, Vec<u8>) {
    let html = std::fs::read_to_string(web_dir.join("index.html")).unwrap_or_default();
    let mut out = String::with_capacity(html.len() + 256);
    let bytes = html.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let matched = if html[i..].starts_with("href=\"") {
            Some("href=\"")
        } else if html[i..].starts_with("src=\"") {
            Some("src=\"")
        } else {
            None
        };
        if let Some(prefix) = matched {
            out.push_str(prefix);
            i += prefix.len();
            let rest = &html[i..];
            if let Some(end) = rest.find('"') {
                let val = &rest[..end];
                if !val.starts_with('#')
                    && !val.starts_with('/')
                    && !val.starts_with("http:")
                    && !val.starts_with("https:")
                {
                    out.push_str(&format!("/v/{version}/{val}"));
                } else {
                    out.push_str(val);
                }
                i += end;
            }
        } else {
            let ch = html[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    if !models_ver.is_empty() {
        if let Some(pos) = out.find("</head>") {
            let meta = format!("  <meta name=\"iris-models\" content=\"{models_ver}\">\n");
            out.insert_str(pos, &meta);
        }
    }
    if let Some((head, rest)) = out.split_once("</head>") {
        (head.as_bytes().to_vec(), rest.as_bytes().to_vec())
    } else {
        (out.into_bytes(), Vec::new())
    }
}

pub fn send_bodies(
    headers: &HeaderMap,
    bodies: &Bodies,
    media_type: &'static str,
    cache_control: &'static str,
    etag: Option<&str>,
) -> Response {
    let enc = headers
        .get(header::ACCEPT_ENCODING)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, media_type)
        .header(header::VARY, "Accept-Encoding")
        .header(header::CACHE_CONTROL, cache_control);
    if let Some(tag) = etag {
        builder = builder.header(header::ETAG, tag);
    }
    if enc.contains("br") {
        builder
            .header(header::CONTENT_ENCODING, "br")
            .body(Body::from(bodies.get_brotli()))
            .unwrap()
    } else if enc.contains("gzip") {
        builder
            .header(header::CONTENT_ENCODING, "gzip")
            .body(Body::from(bodies.get_gzip()))
            .unwrap()
    } else {
        builder.body(Body::from(bodies.plain.clone())).unwrap()
    }
}

pub fn send_cached(
    headers: &HeaderMap,
    bodies: &Bodies,
    media_type: &'static str,
    etag: Option<&str>,
) -> Response {
    send_bodies(headers, bodies, media_type, "no-cache", etag)
}

pub fn json_ok(val: &serde_json::Value) -> Response {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"))
        .body(Body::from(serde_json::to_vec(val).unwrap()))
        .unwrap()
}

pub fn json_err(status: StatusCode, detail: impl Into<String>) -> Response {
    let body = serde_json::to_vec(&serde_json::json!({ "detail": detail.into() })).unwrap();
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))
        .header(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"))
        .body(Body::from(body))
        .unwrap()
}

pub fn mime_for(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "wasm" => "application/wasm",
        "zip" => "application/zip",
        _ => "application/octet-stream",
    }
}

pub fn is_compressible(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase()
            .as_str(),
        "html" | "js" | "mjs" | "css" | "json" | "svg" | "wasm"
    )
}

pub fn etag_matches(if_none_match: Option<&str>, etag: &str) -> bool {
    let Some(hdr) = if_none_match else {
        return false;
    };
    hdr.split(',').any(|part| {
        let p = part.trim();
        p == etag || p.strip_prefix("W/") == Some(etag) || p == "*"
    })
}

pub fn not_modified(etag: &str, cache_control: &'static str) -> Response {
    Response::builder()
        .status(StatusCode::NOT_MODIFIED)
        .header(header::ETAG, etag)
        .header(header::CACHE_CONTROL, cache_control)
        .body(Body::empty())
        .unwrap()
}

pub fn file_etag(meta: &std::fs::Metadata) -> String {
    format!("\"{:x}-{:x}\"", meta.len(), mtime_ns(meta))
}

pub fn serve_file_cached(
    path: &Path,
    if_none_match: Option<&str>,
    cache_control: &'static str,
    download_name: Option<&str>,
) -> Response {
    let Ok(meta) = std::fs::metadata(path) else {
        return json_err(StatusCode::NOT_FOUND, "Not found.");
    };
    let etag = file_etag(&meta);
    if download_name.is_none() && etag_matches(if_none_match, &etag) {
        return not_modified(&etag, cache_control);
    }
    let Ok(bytes) = std::fs::read(path) else {
        return json_err(StatusCode::NOT_FOUND, "Not found.");
    };
    let mut b = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, mime_for(path))
        .header(header::CACHE_CONTROL, cache_control)
        .header(header::ETAG, etag);
    if let Some(name) = download_name {
        b = b.header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"{name}\""),
        );
    }
    b.body(Body::from(bytes)).unwrap()
}

pub fn safe_web_path(web_dir: &Path, rel: &str) -> Option<PathBuf> {
    if rel.contains("..") || rel.starts_with('/') || rel.contains('\\') {
        return None;
    }
    let p = web_dir.join(rel);
    if p.is_file() { Some(p) } else { None }
}
