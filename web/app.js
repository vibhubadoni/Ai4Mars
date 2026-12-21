// Ai4Mars — Stitch UI (Ares Perception workstation) + real spherical panorama.
// Panorama: Perseverance Mastcam-Z Sol 543 mosaic (NASA/JPL-Caltech/ASU,
// Kevin M. Gill, CC BY, via Wikimedia Commons). NASA mosaics are cylindrical
// (horizon band only), so at runtime we embed the band into a full 2:1
// equirectangular sphere — sky extended upward, ground extended downward —
// the same trick PTGui/360cities use. That gives the look-down depth feel
// instead of a flat cylinder. Capture crops from that sphere; segmentation
// is demo-mode until the DeepLabV3 ONNX model is wired from Hugging Face.
const PANO_SRC =
  "https://thumb.wikimedia.org/wikipedia/commons/thumb/2/21/" +
  "Mars2020_-_Sol_543_-_Mastcam-Z_%2852324840984%29.jpg/" +
  "3840px-Mars2020_-_Sol_543_-_Mastcam-Z_%2852324840984%29.jpg";
const CLASSES = [
  { name: "Soil", color: [158, 107, 75] },
  { name: "Bedrock", color: [125, 132, 139] },
  { name: "Sand", color: [201, 169, 120] },
  { name: "Big Rock", color: [184, 74, 50] },
  { name: "NULL", color: [70, 71, 74] },
];

let viewer = null;
let sphereCanvas = null; // equirectangular 8192x4096 (or scaled)

function buildSphere(img) {
  const W = 6144, H = 3072;
  const c = document.createElement("canvas");
  c.width = W; c.height = H;
  const ctx = c.getContext("2d");
  const bandH = Math.round((img.naturalHeight / img.naturalWidth) * W);
  const top = Math.round(H * 0.30); // sky extension
  // sky: solid haze base first (mosaic has black gaps at top), then stretch
  const skyBase = ctx.createLinearGradient(0, 0, 0, top + 24);
  skyBase.addColorStop(0, "#cdb49a"); skyBase.addColorStop(1, "#e3cdb2");
  ctx.fillStyle = skyBase; ctx.fillRect(0, 0, W, top + 24);
  ctx.globalAlpha = 0.55;
  ctx.drawImage(img, 0, 0, img.naturalWidth, 24, 0, 0, W, top + 24);
  ctx.globalAlpha = 1;
  const skyGrad = ctx.createLinearGradient(0, 0, 0, top + 24);
  skyGrad.addColorStop(0, "rgba(216,190,160,0.55)");
  skyGrad.addColorStop(1, "rgba(216,190,160,0)");
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, W, top + 24);
  // the real panorama band
  ctx.drawImage(img, 0, top, W, bandH);
  // ground: stretch bottom rows downward, darkening toward nadir
  const bottom = top + bandH;
  ctx.drawImage(img, 0, img.naturalHeight - 160, img.naturalWidth, 160,
                0, bottom - 8, W, H - bottom + 8);
  const gndGrad = ctx.createLinearGradient(0, bottom, 0, H);
  gndGrad.addColorStop(0, "rgba(40,22,12,0)");
  gndGrad.addColorStop(1, "rgba(40,22,12,0.45)");
  ctx.fillStyle = gndGrad;
  ctx.fillRect(0, bottom, W, H - bottom);
  return c;
}

function initPano() {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    sphereCanvas = buildSphere(img);
    viewer = pannellum.viewer("panorama", {
        type: "equirectangular",
        panorama: sphereCanvas.toDataURL("image/jpeg", 0.88),
        autoLoad: true,
        compass: true,
        hfov: 68,
        minHfov: 30,
        maxHfov: 110,
        pitch: -4,
        yaw: 0,
        mouseZoom: true,
        showZoomCtrl: false,
        showFullscreenCtrl: false,
      });
      viewer.on("load", updateHud);
      setInterval(updateHud, 200);
  };
  img.src = PANO_SRC;
}

function updateHud() {
  if (!viewer) return;
  const az = document.getElementById("hud-azimuth");
  if (az) az.textContent = "AZ " + ((viewer.getYaw() + 360) % 360).toFixed(1) + "°";
  document.querySelectorAll("span,div").forEach((el) => {
    if (el.children.length === 0 && /^-?\d+\.\d°$/.test(el.textContent.trim()) &&
        el.dataset.elev !== "no") el.textContent = viewer.getPitch().toFixed(1) + "°";
  });
  const fov = document.getElementById("hud-fov");
  if (fov) fov.textContent = "FOV " + Math.round(viewer.getHfov()) + "°";
}

// --- capture + demo segmentation -------------------------------------------
const captureCanvas = document.getElementById("capture-canvas");
const maskCanvas = document.getElementById("mask-canvas");
let lastCapture = null;

function captureView() {
  if (!viewer || !sphereCanvas) return;
  const W = sphereCanvas.width, H = sphereCanvas.height;
  const yaw = viewer.getYaw(), pitch = viewer.getPitch(), hfov = viewer.getHfov();
  const cropW = (hfov / 360) * W * 0.8;
  const cropH = cropW;
  const cx = ((yaw + 180) / 360) * W;
  const cy = Math.min(H - cropH / 2, Math.max(cropH / 2, ((90 - pitch) / 180) * H));
  const ctx = captureCanvas.getContext("2d");
  for (const dx of [-W, 0, W]) {
    ctx.drawImage(sphereCanvas, cx - cropW / 2 + dx, cy - cropH / 2,
                  cropW, cropH, 0, 0, 512, 512);
  }
  lastCapture = ctx.getImageData(0, 0, 512, 512);
  runSegmentation();
}

function demoSegment(img) {
  const { data, width, height } = img;
  const mask = new ImageData(width, height);
  const counts = [0, 0, 0, 0, 0];
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const r = data[i], g = data[i + 1], b = data[i + 2];
      const bright = (r + g + b) / 3, warm = r - b;
      let cls;
      if (y < height * 0.14 && bright > 150) cls = 4;
      else if (bright < 62) cls = 3;
      else if (warm < 28 && bright > 95) cls = 1;
      else if (bright > 168) cls = 2;
      else cls = 0;
      counts[cls]++;
      const c = CLASSES[cls].color;
      mask.data[i] = c[0]; mask.data[i + 1] = c[1];
      mask.data[i + 2] = c[2]; mask.data[i + 3] = 255;
    }
  }
  const total = width * height;
  return { mask, pct: counts.map((n) => (n / total) * 100), counts };
}

function runSegmentation() {
  if (!lastCapture) return;
  const { mask, pct, counts } = demoSegment(lastCapture);
  maskCanvas.getContext("2d").putImageData(mask, 0, 0);
  // update the Stitch terrain-distribution percentages in place
  const initial = ["38.4%", "26.1%", "21.7%", "9.2%", "4.6%"];
  document.querySelectorAll("span,div").forEach((el) => {
    if (el.children.length === 0) {
      const idx = initial.indexOf(el.textContent.trim());
      if (idx >= 0) el.textContent = pct[idx].toFixed(1) + "%";
    }
  });
  const circles = document.querySelectorAll('circle[stroke-dasharray]');
  let offset = 0;
  circles.forEach((cEl, i) => {
    if (i >= 5) return;
    const len = (pct[i] / 100) * 251.33;
    cEl.setAttribute("stroke-dasharray", len.toFixed(2) + " 251.33");
    cEl.setAttribute("stroke-dashoffset", (-offset).toFixed(2));
    offset += len;
  });
  const pxInitial = ["301,990 px", "205,259 px", "170,656 px", "72,352 px", "36,175 px"];
  document.querySelectorAll("div").forEach((el) => {
    if (el.children.length === 0) {
      const idx = pxInitial.indexOf(el.textContent.trim());
      if (idx >= 0) el.textContent = counts[idx].toLocaleString("en-IN") + " px";
    }
  });
}

// --- wire Stitch controls ----------------------------------------------------
document.getElementById("btn-run-inference")
  ?.addEventListener("click", captureView);
document.getElementById("pano-pan-left")
  ?.addEventListener("click", () => viewer && viewer.setYaw(viewer.getYaw() - 30, true));
document.getElementById("pano-pan-right")
  ?.addEventListener("click", () => viewer && viewer.setYaw(viewer.getYaw() + 30, true));
document.getElementById("pano-zoom-in")
  ?.addEventListener("click", () => viewer && viewer.setHfov(viewer.getHfov() - 12, true));
document.getElementById("pano-zoom-out")
  ?.addEventListener("click", () => viewer && viewer.setHfov(viewer.getHfov() + 12, true));
document.getElementById("pano-reset")
  ?.addEventListener("click", () => viewer && viewer.lookAt(-4, 0, 68, true));
document.getElementById("toggle-mask-btn")?.addEventListener("click", () => {
  const o = document.getElementById("segmentation-svg-overlay");
  if (o) o.style.opacity = o.style.opacity === "0" ? "0.48" : "0";
});
document.getElementById("toggle-boxes-btn")?.addEventListener("click", () => {
  const o = document.getElementById("region-callouts-layer");
  if (o) o.style.display = o.style.display === "none" ? "" : "none";
});

// tabs: terrain / navigation / science + drawer tabs
function wireTabs(pairs) {
  pairs.forEach(([btnId, panelId]) => {
    document.getElementById(btnId)?.addEventListener("click", () => {
      pairs.forEach(([b, p]) => {
        const panel = document.getElementById(p);
        if (panel) panel.style.display = p === panelId ? "" : "none";
      });
    });
  });
}
wireTabs([
  ["ws-tab-terrain", "ws-panel-terrain"],
  ["ws-tab-navigation", "ws-panel-navigation"],
  ["ws-tab-science", "ws-panel-science"],
]);
wireTabs([
  ["drawer-tab-navcam", "drawer-panel-navcam"],
  ["drawer-tab-mask", "drawer-panel-mask"],
  ["drawer-tab-history", "drawer-panel-history"],
  ["drawer-tab-metrics", "drawer-panel-metrics"],
]);
document.getElementById("drawer-collapse-btn")?.addEventListener("click", () => {
  const body = document.getElementById("drawer-body");
  if (body) body.style.display = body.style.display === "none" ? "" : "none";
});

initPano();
