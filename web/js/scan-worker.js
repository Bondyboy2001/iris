// The quick scan, off the page's thread so the page stays smooth. The work is Rust (rust/iris-scan); this decodes the
// photo, which browsers do fastest, and passes its pixels over.

const MODELS = ["cardcrop-web.onnx", "numread.onnx", "edition.onnx"];
const SIZE = 256;

/** @type {any} The Rust module's functions. */
let scan = null;
const canvas = new OffscreenCanvas(SIZE, SIZE);
const pen = canvas.getContext("2d", { willReadFrequently: true });

/** @param {string} url */
async function get(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response;
}

/** Puts bytes where Rust can read them. @param {Uint8Array | Uint8ClampedArray} bytes */
function give(bytes) {
  const at = scan.buffer(bytes.length);
  new Uint8Array(scan.memory.buffer, at, bytes.length).set(bytes);
}

/** x, y, width and height from Rust. @param {number} at @returns {[number, number, number, number]} */
const area = (at) => /** @type {any} */ ([...new Uint32Array(scan.memory.buffer, at, 4)]);

/** @param {string} models where they're served from */
async function start(models) {
  const [module, number, edition, ...weights] = await Promise.all([
    get(new URL("../scan.wasm", import.meta.url).href).then((r) => r.arrayBuffer()).then((b) => WebAssembly.instantiate(b)),
    get(models + "numread.json").then((r) => r.json()),
    get(models + "edition.json").then((r) => r.json()),
    ...MODELS.map((name) => get(models + name).then((r) => r.arrayBuffer())),
  ]);
  scan = module.instance.exports;
  for (const model of weights) {
    give(new Uint8Array(model));
    if (!scan.add_model()) throw new Error("a model didn't load");
  }
  scan.start(number.ultra_sure, number.ultra_gap, edition.hi_prob, edition.lo_prob, edition.temp);
}

/** @param {Blob} photo @param {string[]} setCodes */
async function read(photo, setCodes) {
  const image = await createImageBitmap(photo);
  try {
    canvas.width = canvas.height = SIZE;
    pen.fillStyle = "rgb(114,114,114)";
    pen.fillRect(0, 0, SIZE, SIZE);
    pen.imageSmoothingQuality = "high";
    pen.drawImage(image, ...area(scan.place(image.width, image.height)));
    give(pen.getImageData(0, 0, SIZE, SIZE).data);
    const found = scan.find_card(image.width, image.height);
    if (!found) return null;

    give(new TextEncoder().encode(setCodes.join("\n")));
    scan.set_codes();
    const [x, y, w, h] = area(found);
    canvas.width = w;
    canvas.height = h;
    pen.drawImage(image, -x, -y);
    give(pen.getImageData(0, 0, w, h).data);
    const length = scan.read_card();
    if (!length) return null;
    return JSON.parse(new TextDecoder().decode(new Uint8Array(scan.memory.buffer, scan.buffer(length), length)));
  } finally {
    image.close();
  }
}

self.onmessage = async ({ data }) => {
  if (data.models) {
    await start(data.models);
    self.postMessage({ ready: true });
  } else {
    self.postMessage({ id: data.id, read: await read(data.photo, data.setCodes).catch(() => null) });
  }
};
// Without this a failed start would go unnoticed.
self.onunhandledrejection = (event) => { throw event.reason; };
