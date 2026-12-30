// Samples one frame per second from a local video and times two image models on WebGPU.
import * as ort from "./vendor/ort.webgpu.bundle.min.mjs";
import { ALL_FORMATS, BlobSource, CanvasSink, Input } from "./vendor/mediabunny.min.mjs";
import { resizeBicubic } from "./resize.js";

const SIZE = 224, BATCH = 8;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const $ = id => document.getElementById(id);
const el = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
const status = (text, bad) => { $("status").textContent = text; $("status").className = bad ? "bad" : ""; };
const minutes = s => s < 60 ? `${Math.max(1, Math.round(s))} s` : `${(s / 60).toFixed(1)} min`;
const megabytes = b => `${Math.round(b / 1e6)} MB`;

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1;  // the graphics card does the work; threads need special server settings

// --- Reading video -------------------------------------------------------------------------

let full;  // canvas of the video's own size

// Whole frame squashed to 224x224 and normalized, exactly as in 2_extract_features.py.
function toPixels(image, width, height, out, offset) {
  if (full?.canvas.width !== width || full.canvas.height !== height)
    full = new OffscreenCanvas(width, height).getContext("2d", {willReadFrequently: true, alpha: false});
  full.drawImage(image, 0, 0, width, height);
  const rgb = resizeBicubic(full.getImageData(0, 0, width, height).data, width, height, SIZE), n = SIZE * SIZE;
  for (let c = 0; c < 3; c++)
    for (let i = 0; i < n; i++) out[offset + c * n + i] = (rgb[3 * i + c] / 255 - MEAN[c]) / STD[c];
}

// First choice: read the file's video track directly and decode it with WebCodecs.
async function openDirect(file) {
  const input = new Input({formats: ALL_FORMATS, source: new BlobSource(file)});
  const track = await input.getPrimaryVideoTrack();
  if (!track) throw Error("no video track found");
  const codec = await track.getCodecParameterString() ?? track.codec ?? "unknown codec";
  if (!await track.canDecode()) throw Error(`this browser cannot decode ${codec}`);
  const sink = new CanvasSink(track, {poolSize: 2}), first = Math.max(0, await track.getFirstTimestamp());
  return {
    method: "WebCodecs", codec, color: (await track.getColorSpace()).matrix ?? "missing, so colors may be slightly off", width: track.displayWidth, height: track.displayHeight,
    duration: await track.computeDuration(),
    async *frames(seconds) {
      for await (const f of sink.canvasesAtTimestamps(seconds.map(s => Math.max(s, first)))) if (f) yield f.canvas;
    },
    close: () => input.dispose(),
  };
}

// Fallback: the browser's normal player, jumping from second to second. Slower.
async function openPlayer(file) {
  const video = Object.assign(document.createElement("video"), {muted: true, preload: "auto", src: URL.createObjectURL(file)});
  const event = name => new Promise((ok, no) => {
    video.addEventListener(name, ok, {once: true});
    video.addEventListener("error", () => no(Error("the browser's player cannot open it either")), {once: true});
    setTimeout(() => no(Error("the browser's player did not respond")), 20000);
  });
  await event("loadeddata");
  if (!video.videoWidth) throw Error("the browser's player shows no picture");
  return {
    method: "video player", codec: "not reported", color: "not reported", width: video.videoWidth, height: video.videoHeight, duration: video.duration,
    async *frames(seconds) { for (const s of seconds) { const done = event("seeked"); video.currentTime = s + 0.001; await done; yield video; } },
    close: () => URL.revokeObjectURL(video.src),
  };
}

async function openVideo(file) {
  try { return await openDirect(file); }
  catch (first) {
    try { return Object.assign(await openPlayer(file), {note: first.message}); }
    catch (second) { throw Error(`This browser cannot read the video: ${first.message}; ${second.message}.`); }
  }
}

async function readFrames(video, seconds) {
  const step = 3 * SIZE * SIZE, batches = [];
  let count = 0, batch;
  const start = performance.now();
  for await (const image of video.frames(seconds)) {
    if (count % BATCH === 0) batches.push(batch = new Float32Array(BATCH * step));
    toPixels(image, video.width, video.height, batch, (count % BATCH) * step);
    count++;
    if (count % 5 === 0) { $("progress").value = count / seconds.length; status(`Reading video: ${count} of ${seconds.length} frames`); }
  }
  if (!count) throw Error("No frames could be read from this video.");
  batches[batches.length - 1] = batch.subarray(0, ((count - 1) % BATCH + 1) * step);
  return {batches, count, seconds: (performance.now() - start) / 1000};
}

// --- Models --------------------------------------------------------------------------------

async function download(entry) {
  const response = await fetch(entry.file);
  if (!response.ok) throw Error(`${entry.file} is missing`);
  const data = new Uint8Array(entry.bytes), reader = response.body.getReader();
  for (let at = 0;;) {
    const {done, value} = await reader.read();
    if (done) { if (at !== entry.bytes) throw Error(`${entry.file} is incomplete`); return data; }
    data.set(value, at); at += value.length;
    $("progress").value = at / entry.bytes;
  }
}

const run = async (session, data) => (await session.run({image: new ort.Tensor("float32", data, [data.length / (3 * SIZE * SIZE), 3, SIZE, SIZE])})).features.data;

function cosine(a, b) {
  let ab = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i]; }
  return ab / Math.sqrt(aa * bb);
}

async function testModel(entry, video) {
  status(`${entry.label}: loading`);
  let data = await download(entry);
  let start = performance.now();
  status(`${entry.label}: preparing the graphics card`);
  const session = await ort.InferenceSession.create(data, {executionProviders: ["webgpu"]});
  data = null;
  const check = Float32Array.from({length: 3 * SIZE * SIZE}, (_, i) => Math.sin(i / 50));
  const agreement = cosine(await run(session, check), entry.expected);
  await run(session, video.batches[0]);  // the first full batch compiles shaders
  const setup = (performance.now() - start) / 1000;

  const features = [];
  start = performance.now();
  for (const [i, batch] of video.batches.entries()) {
    features.push(Float32Array.from(await run(session, batch)));
    $("progress").value = (i + 1) / video.batches.length;
    status(`${entry.label}: batch ${i + 1} of ${video.batches.length}`);
  }
  const seconds = (performance.now() - start) / 1000;
  await session.release();
  return {key: entry.key, label: entry.label, bytes: entry.bytes, setup, agreement, rate: video.count / seconds, features};
}

// --- Page ----------------------------------------------------------------------------------

async function describeGpu() {
  if (!navigator.gpu) throw Error(isSecureContext ? "This browser does not support WebGPU." : "WebGPU needs https:// or http://127.0.0.1.");
  const adapter = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
  if (!adapter) throw Error("This browser supports WebGPU, but found no usable graphics card.");
  if (!adapter.features.has("shader-f16")) throw Error("This graphics card or browser lacks 16-bit WebGPU support, which these models need.");
  const i = adapter.info ?? {};
  return [i.vendor, i.architecture, i.description].filter(Boolean).join(" ") || "not reported";
}

function table(rows) {
  const t = el("table"), box = el("div", undefined, "scroll");
  rows.forEach((cells, r) => { const tr = el("tr"); cells.forEach((c, i) => tr.append(el(r === 0 || i === 0 ? "th" : "td", c))); t.append(tr); });
  box.append(t); return box;
}

function show(report) {
  const {file, gpu, video, read, models, errors} = report, readHour = 3600 * read.seconds / read.count;
  const computer = [["This test", ""], ["Graphics card", gpu], ["Browser", navigator.userAgent],
    ["Video", `${file.type || "unknown type"}, ${megabytes(file.size)}, ${video.codec}, ${video.width}×${video.height}, ${minutes(video.duration)}`],
    ["Color standard", video.color],
    ["Read with", video.method + (video.note ? ` (${video.note})` : "")],
    ["Reading speed", `${(read.count / read.seconds).toFixed(1)} frames per second (one frame per second of video)`]];
  const speed = [["Model", ...models.map(m => m.label)],
    ["Download", ...models.map(m => megabytes(m.bytes))],
    ["Getting ready, after download", ...models.map(m => minutes(m.setup))],
    ["Frames per second", ...models.map(m => m.rate.toFixed(0))],
    ["One hour of video: reading + model", ...models.map(m => `${minutes(readHour + 3600 / m.rate)} (${minutes(readHour)} + ${minutes(3600 / m.rate)})`)],
    ["Computes correctly", ...models.map(m => m.agreement > 0.999 ? "yes" : `NO (agreement ${m.agreement.toFixed(3)})`)]];
  const copy = el("button", "Copy results");
  const lines = [...computer, ...(models.length ? speed : []), ...errors.map(e => ["Problem", e])].map(r => r.join("\t")).join("\n");
  copy.onclick = async () => { try { await navigator.clipboard.writeText(lines); copy.textContent = "Copied"; } catch { copy.textContent = "Copying was blocked; select the text instead"; } };
  $("results").replaceChildren(el("h2", "Speed"), ...(models.length ? [table(speed)] : []), ...errors.map(e => el("p", e, "bad")),
    el("h2", "Computer and video"), table(computer),
    el("p", "Browsers do not report graphics memory. To see it, watch this browser in Activity Monitor (Mac) or Task Manager (Windows) during the test.", "dim"), copy);
}

let gpu;
async function test() {
  const file = $("file").files[0], limit = +$("length").value;
  $("run").disabled = $("file").disabled = true; $("progress").hidden = false; $("progress").value = 0; $("results").replaceChildren();
  let video;
  try {
    status("Opening the video");
    video = await openVideo(file);
    const total = Math.max(1, Math.floor(limit ? Math.min(limit, video.duration) : video.duration));
    const read = await readFrames(video, Array.from({length: total}, (_, i) => i));
    const report = {file, gpu, video, read, models: [], errors: []};
    window.lastReport = report;
    for (const entry of await (await fetch("models.json")).json()) {
      try { report.models.push(await testModel(entry, read)); }
      catch (e) { report.errors.push(`${entry.label} failed: ${e.message}`); }
      show(report);
    }
    status(report.errors.length ? "Finished with problems." : "Finished.", report.errors.length > 0);
  } catch (e) { status(e.message, true); }
  video?.close();
  $("progress").hidden = true; $("run").disabled = $("file").disabled = false;
}
$("run").onclick = test;
$("file").onchange = () => { $("run").disabled = !gpu || !$("file").files.length; };
describeGpu().then(name => { gpu = name; status("Ready. This browser supports WebGPU."); $("file").onchange(); }, e => status(e.message, true));
