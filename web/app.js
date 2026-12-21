// Ai4Mars web app — stage 2: 360 panorama + capture + demo segmentation.
// Stage 4 replaces demoSegment() with the DeepLabV3 ONNX model loaded from
// Hugging Face (vibhubadoni/marssegmentation) via ONNX Runtime Web.
const PANO_URL =
  "https://thumb.wikimedia.org/wikipedia/commons/thumb/9/9a/" +
  "PIA16453-MarsCuriosityRover-RocknestPanorama-20121126.jpg/" +
  "3840px-PIA16453-MarsCuriosityRover-RocknestPanorama-20121126.jpg";
const PANO_HAOV = 360;
const PANO_VAOV = 79; // 13726x3008 cylindrical panorama
const CLASSES = [
  { name: "Soil", color: [165, 42, 42] },
  { name: "Bedrock", color: [128, 128, 128] },
  { name: "Sand", color: [255, 210, 63] },
  { name: "Big rock", color: [255, 64, 48] },
];

// --- design mockup switcher -------------------------------------------------
document.querySelectorAll("[data-design-btn]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.body.dataset.design = btn.dataset.designBtn;
    document.querySelectorAll("[data-design-btn]").forEach((b) =>
      b.classList.toggle("active", b === btn));
    setTimeout(() => viewer && viewer.resize(), 60);
  });
});

// --- clock ------------------------------------------------------------------
setInterval(() => {
  document.getElementById("clock").textContent =
    new Date().toISOString().slice(11, 19) + " UTC";
}, 1000);

// --- panorama ---------------------------------------------------------------
const panoImg = new Image();
panoImg.crossOrigin = "anonymous";
panoImg.src = PANO_URL;

const viewer = pannellum.viewer("panorama", {
  type: "equirectangular",
  panorama: PANO_URL,
  haov: PANO_HAOV,
  vaov: PANO_VAOV,
  vOffset: 4,
  autoLoad: true,
  compass: true,
  hfov: 90,
  minHfov: 35,
  maxHfov: 110,
  pitch: -6,
  yaw: 20,
  mouseZoom: true,
  showZoomCtrl: true,
  showFullscreenCtrl: true,
});

function updateReadout() {
  document.getElementById("yaw").textContent = Math.round(viewer.getYaw()) + "°";
  document.getElementById("pitch").textContent = Math.round(viewer.getPitch()) + "°";
  document.getElementById("fov").textContent = Math.round(viewer.getHfov()) + "°";
}
viewer.on("load", updateReadout);
setInterval(updateReadout, 250);

// --- capture: crop the current view out of the panorama ---------------------
const captureCanvas = document.getElementById("capture-canvas");
const maskCanvas = document.getElementById("mask-canvas");
let lastCapture = null; // ImageData 512x512

function captureView() {
  if (!panoImg.complete || !panoImg.naturalWidth) {
    alert("Panorama is still loading — try again in a second.");
    return;
  }
  const W = panoImg.naturalWidth, H = panoImg.naturalHeight;
  const yaw = viewer.getYaw(), pitch = viewer.getPitch(), hfov = viewer.getHfov();
  const cropW = (hfov / PANO_HAOV) * W * 0.62; // capture-frame region
  const cropH = cropW * (H / W) * (PANO_HAOV / PANO_VAOV) * 0.62;
  let cx = ((yaw + 180) / 360) * W;
  let cy = ((PANO_VAOV / 2 - pitch) / PANO_VAOV) * H;
  cy = Math.max(cropH / 2, Math.min(H - cropH / 2, cy));
  const ctx = captureCanvas.getContext("2d");
  // draw with horizontal wrap so captures near the seam still work
  for (const dx of [-W, 0, W]) {
    ctx.drawImage(panoImg, cx - cropW / 2 + dx, cy - cropH / 2, cropW, cropH,
                  0, 0, 512, 512);
  }
  lastCapture = ctx.getImageData(0, 0, 512, 512);
  runSegmentation();
}

// --- demo segmentation (placeholder until ONNX model is wired) --------------
function demoSegment(img) {
  const { data, width, height } = img;
  const mask = new ImageData(width, height);
  const counts = [0, 0, 0, 0];
  let hazardPixels = 0, hazardTotal = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const bright = (r + g + b) / 3;
      const warm = r - b;
      let cls;
      if (y < height * 0.16 && bright > 150) cls = 2;            // sky/haze -> sand tone
      else if (bright < 62) cls = 3;                             // dark rocks/shadow
      else if (warm < 28 && bright > 95) cls = 1;                // grey bedrock
      else if (bright > 168) cls = 2;                            // bright sand
      else cls = 0;                                              // soil
      counts[cls]++;
      const c = CLASSES[cls].color;
      mask.data[i] = c[0]; mask.data[i + 1] = c[1];
      mask.data[i + 2] = c[2]; mask.data[i + 3] = 255;
      if (y > height * 0.62 && x > width * 0.3 && x < width * 0.7) {
        hazardTotal++;
        if (cls === 3 || cls === 1) hazardPixels++;
      }
    }
  }
  const total = width * height;
  return {
    mask,
    pct: counts.map((n) => (n / total) * 100),
    hazard: hazardTotal ? hazardPixels / hazardTotal : 0,
  };
}

function runSegmentation() {
  if (!lastCapture) return;
  const { mask, pct, hazard } = demoSegment(lastCapture);
  renderMask(mask);
  renderLegend(pct);
  renderDonut(pct);
  renderHazard(pct, hazard);
}

function renderMask(mask) {
  const ctx = maskCanvas.getContext("2d");
  const overlay = document.getElementById("overlay").checked;
  if (overlay && lastCapture) {
    const tmp = document.createElement("canvas");
    tmp.width = tmp.height = 512;
    tmp.getContext("2d").putImageData(mask, 0, 0);
    ctx.putImageData(lastCapture, 0, 0);
    ctx.globalAlpha = document.getElementById("opacity").value / 100;
    ctx.drawImage(tmp, 0, 0);
    ctx.globalAlpha = 1;
  } else {
    ctx.putImageData(mask, 0, 0);
  }
}

function renderLegend(pct) {
  document.getElementById("legend").innerHTML = CLASSES.map((c, i) =>
    `<li><span><span class="swatch" style="background:rgb(${c.color})"></span>${c.name}</span><b>${pct[i].toFixed(0)}%</b></li>`
  ).join("");
  const safe = Math.max(0, 100 - pct[3] - pct[1] * 0.5);
  document.getElementById("safe-pct").textContent = safe.toFixed(0) + "%";
}

function renderDonut(pct) {
  const ctx = document.getElementById("donut").getContext("2d");
  ctx.clearRect(0, 0, 150, 150);
  let start = -Math.PI / 2;
  pct.forEach((p, i) => {
    const sweep = (p / 100) * Math.PI * 2;
    ctx.beginPath();
    ctx.arc(75, 75, 62, start, start + sweep);
    ctx.arc(75, 75, 44, start + sweep, start, true);
    ctx.closePath();
    ctx.fillStyle = `rgb(${CLASSES[i].color})`;
    ctx.fill();
    start += sweep;
  });
}

function renderHazard(pct, hazard) {
  const box = document.getElementById("hazard");
  const title = document.getElementById("hazard-title");
  const text = document.getElementById("hazard-text");
  const hazardPct = Math.round(hazard * 100);
  box.className = "hazard " + (hazard < 0.18 ? "good" : hazard < 0.38 ? "risky" : "bad");
  title.textContent = hazard < 0.18 ? "✓ Traversable"
    : hazard < 0.38 ? "⚠ Caution — rough ground" : "✕ Hazard — do not drive";
  text.textContent =
    `Rock + bedrock cover ${hazardPct}% of the drive corridor ` +
    `(lower centre of the captured view). Big rock overall: ${pct[3].toFixed(0)}%. ` +
    (hazard < 0.18 ? "Mostly soil/sand ahead — a rover could proceed slowly."
      : hazard < 0.38 ? "Pick a line around the rocks or capture another heading."
      : "High obstacle density — choose a different heading.");
}

document.getElementById("capture").addEventListener("click", captureView);
document.getElementById("overlay").addEventListener("change", runSegmentation);
document.getElementById("opacity").addEventListener("input", runSegmentation);
document.getElementById("upload").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    const ctx = captureCanvas.getContext("2d");
    ctx.drawImage(img, 0, 0, 512, 512);
    lastCapture = ctx.getImageData(0, 0, 512, 512);
    runSegmentation();
  };
  img.src = URL.createObjectURL(file);
});

// initial legend/donut state
renderLegend([42, 28, 19, 11]);
renderDonut([42, 28, 19, 11]);
document.getElementById("safe-pct").textContent = "—";
