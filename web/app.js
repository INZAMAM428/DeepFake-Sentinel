const $ = (id) => document.getElementById(id);
let report,
  selected = 0,
  peak = 0,
  boxed = true,
  busy = false;
const pct = (v) => (v == null ? "—" : (v * 100).toFixed(1) + "%");
function status(text, error = false) {
  $("status").textContent = text;
  $("status").className = error ? "error" : "";
}
function toggle() {
  const r = report.samples[selected];
  $("box").hidden = !boxed || !r.box;
  $("detect").classList.toggle("active", boxed);
  $("original").classList.toggle("active", !boxed);
  if (r.box) {
    const [x, y, w, h] = r.box;
    Object.assign($("box").style, {
      left: x * 100 + "%",
      top: y * 100 + "%",
      width: w * 100 + "%",
      height: h * 100 + "%",
    });
  }
}
function frame(i) {
  selected = i;
  const r = report.samples[i];
  $("frame").src = r.image;
  $("selected").textContent = pct(r.score);
  $("detail").textContent =
    r.width +
    " × " +
    r.height +
    "  ·  " +
    r.face_count +
    " face" +
    (r.face_count === 1 ? "" : "s") +
    " detected";
  $("where").textContent =
    report.kind === "Video"
      ? "Frame " + r.frame + " · ≈ " + r.seconds.toFixed(2) + " s"
      : "Still image";
  $("detect").disabled = !r.box;
  Array.from($("strip").children).forEach((b, j) =>
    b.classList.toggle("active", j === i),
  );
  toggle();
}
function explain() {
  const r = report.samples[peak],
    values = r.sensitivity;
  $("map").hidden = !values;
  $("tiles").replaceChildren();
  $("jump").disabled = !values;
  $("caption").textContent = values
    ? "Peak frame · 4 × 4 grid"
    : "No sensitivity map";
  $("description").textContent = values
    ? "Brighter tiles changed the score more when hidden. This does not locate a forgery."
    : r.box
      ? "Enable Explain peak and analyze again."
      : "No frontal face was found.";
  $("legend").textContent = values
    ? "Hover or focus a tile for the score change."
    : "";
  if (!values) return;
  $("crop").src = r.crop;
  const max = Math.max(0.00001, ...values.map(Math.abs));
  values.forEach((delta, i) => {
    const tile = document.createElement("button");
    const info =
      "Tile " +
      (i + 1) +
      " · " +
      (delta >= 0 ? "−" : "+") +
      (100 * Math.abs(delta)).toFixed(1) +
      " percentage points";
    tile.style.background =
      "rgba(255,147,24," + (Math.abs(delta) / max) * 0.8 + ")";
    tile.setAttribute("aria-label", info);
    tile.onmouseenter =
      tile.onfocus =
      tile.onclick =
        () => ($("legend").textContent = info);
    $("tiles").append(tile);
  });
}
function display(isDemo) {
  const s = report.summary,
    video = report.kind === "Video";
  peak = Math.max(
    0,
    report.samples.findIndex((x) => x.score === s.peak),
  );
  $("review").hidden = false;
  $("empty").hidden = true;
  $("name").textContent = report.filename;
  $("scoreTitle").textContent = video
    ? "Median deepfake score"
    : "Deepfake class score";
  $("score").textContent = pct(s.median);
  $("fill").style.width = (s.median ?? 0) * 100 + "%";
  $("mark").textContent = s.scored ? "Uncalibrated" : "No score";
  $("coverage").textContent = s.scored + " / " + s.frames;
  $("peak").textContent = pct(s.peak);
  $("caution").textContent = !s.scored
    ? "No scorable face. Try a larger, front-facing subject. An absent score provides no authenticity evidence."
    : isDemo
      ? "Known real photo. This sample illustrates a possible false alarm. A high score alone cannot establish manipulation."
      : "A model score is not a probability of fraud. Compression, lighting and cropping can change it." +
        (s.scored < s.frames ? " Unscored frames are excluded." : "");
  $("timeline").hidden = !video;
  $("strip").replaceChildren();
  if (video)
    report.samples.forEach((r, i) => {
      const b = document.createElement("button"),
        img = new Image();
      img.src = r.image;
      img.alt = "";
      b.append(img, r.seconds.toFixed(1) + "s · " + pct(r.score));
      b.onclick = () => frame(i);
      $("strip").append(b);
    });
  boxed = true;
  frame(peak);
  explain();
  status(
    (isDemo
      ? "Reference photo · NASA"
      : video
        ? "Video · " +
          s.frames +
          " of " +
          report.requested +
          " requested samples"
        : "Image") + " · Analysis complete",
  );
}
function clear() {
  report = null;
  $("review").hidden = true;
  $("empty").hidden = false;
  $("strip").replaceChildren();
  $("tiles").replaceChildren();
  for (const id of ["crop", "frame"]) $(id).removeAttribute("src");
  $("name").textContent = "";
  status("Select a file to begin.");
}
async function analyze(file) {
  if (busy) return;
  if (file && file.size > 80 * 1024 * 1024)
    return status("File exceeds 80 MiB.", true);
  busy = true;
  clear();
  for (const id of ["clear", "pick", "example", "count", "explain"])
    $(id).disabled = true;
  status("Running local inference…");
  $("empty").textContent =
    "Analyzing " +
    (file ? file.name : "the NASA sample") +
    " on this computer…";
  try {
    let url = "/api/demo",
      options = {};
    if (file) {
      let body = new FormData();
      body.append("file", file);
      url =
        "/api/analyze?samples=" +
        $("count").value +
        "&explain=" +
        $("explain").checked;
      options = { method: "POST", body };
    }
    const r = await fetch(url, options),
      data = await r.json();
    if (!r.ok)
      throw Error(
        typeof data.detail === "string"
          ? data.detail
          : "Check the file and settings.",
      );
    report = data;
    report.example = !file;
    display(!file);
  } catch (e) {
    status(e.message, true);
  } finally {
    busy = false;
    $("empty").textContent =
      "Drop an image or video here, or use Open media. Up to 80 MiB and five minutes.";
    for (const id of ["clear", "pick", "example", "count", "explain"])
      $(id).disabled = false;
  }
}
function download(csv) {
  const rows = report.samples.map(({ image, crop, ...rest }) => rest);
  const data = csv
    ? [
        "frame,approx_seconds,faces,deepfake_class_score",
        ...rows.map((r) =>
          [r.frame, r.seconds, r.face_count, r.score].join(","),
        ),
      ].join("\r\n")
    : JSON.stringify(
        {
          ...report,
          samples: rows,
          interpretation:
            "Uncalibrated class scores, not proof of authenticity. Largest detected face per frame. Boxes normalized as x,y,width,height. Occlusion deltas are original minus masked score.",
        },
        null,
        2,
      );
  const a = document.createElement("a");
  a.download = "sentinel-report." + (csv ? "csv" : "json");
  a.href = URL.createObjectURL(
    new Blob([data], { type: csv ? "text/csv" : "application/json" }),
  );
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
}
$("pick").onclick = () => $("file").click();
$("file").onchange = (e) => {
  const f = e.target.files[0];
  e.target.value = "";
  if (f) analyze(f);
};
$("example").onclick = () => analyze();
$("clear").onclick = clear;
$("original").onclick = () => {
  boxed = false;
  toggle();
};
$("detect").onclick = () => {
  boxed = true;
  toggle();
};
$("jump").onclick = () => frame(peak);
$("csv").onclick = () => download(true);
$("json").onclick = () => download(false);
window.ondragover = (e) => {
  e.preventDefault();
  document.body.classList.add("drag");
};
window.ondragleave = () => document.body.classList.remove("drag");
window.ondrop = (e) => {
  e.preventDefault();
  document.body.classList.remove("drag");
  if (e.dataTransfer.files.length) analyze(e.dataTransfer.files[0]);
};
analyze();
