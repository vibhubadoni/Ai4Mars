// Stage 1 skeleton: legend + panorama file preview.
// Stage 2 adds the 360 viewer; stage 4 loads ../model/model.onnx with
// ONNX Runtime Web and runs segmentation fully in the browser.
const CLASSES = [
  { name: "soil", color: "rgb(165,42,42)" },
  { name: "bedrock", color: "rgb(128,128,128)" },
  { name: "sand", color: "rgb(255,255,0)" },
  { name: "big rock", color: "rgb(255,0,0)" },
];

const legend = document.getElementById("legend");
for (const c of CLASSES) {
  const li = document.createElement("li");
  li.innerHTML = `<span class="swatch" style="background:${c.color}"></span>${c.name}`;
  legend.appendChild(li);
}

document.getElementById("pano-file").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    const ctx = document.getElementById("capture").getContext("2d");
    ctx.drawImage(img, 0, 0, 512, 512);
  };
  img.src = URL.createObjectURL(file);
});
