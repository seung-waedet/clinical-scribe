"use strict";

const $ = (sel) => document.querySelector(sel);
const SECTIONS = [
  ["subjective", "Subjective"],
  ["objective", "Objective"],
  ["assessment", "Assessment"],
  ["plan", "Plan"],
];
const STATUS_LABEL = {
  supported: "Source linked",
  weak: "Check source",
  unsupported: "No source found by the checker",
};
const FLAG_ICON = { warning: "alert-octagon", caution: "alert-triangle", info: "info" };
const KIND_LABEL = { interaction: "Interaction", dose: "Dose", guideline: "Guideline fit" };
const POLL_MS = 2000;

const state = { result: null, caseId: null, recorder: null, chunks: [], segStart: {} };

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "dataset") Object.assign(node.dataset, v);
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) node.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c == null || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

function icon(name) {
  return el("i", { "data-lucide": name, "aria-hidden": "true" });
}

function refreshIcons() {
  if (window.lucide) window.lucide.createIcons();
}

function mmss(t) {
  const m = Math.floor(t / 60);
  const s = Math.floor(t % 60);
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function setStatus(text, isError = false) {
  const s = $("#status");
  s.textContent = text;
  s.classList.toggle("error", isError);
}

/* Transcript */
function renderTranscript(transcript) {
  const box = $("#transcript");
  box.replaceChildren();
  const hasTiming = !/ACI-Bench/.test(transcript.asr_model);
  for (const seg of transcript.segments) {
    const time = hasTiming
      ? el("button", { class: "time-link", type: "button", title: "Play from here", onclick: () => seek(seg.start) },
          el("time", {}, mmss(seg.start)))
      : el("time", {}, "");
    box.append(
      el("div", { class: `seg ${seg.speaker}`, id: `seg-${seg.id}` },
        time,
        el("span", { class: "who" }, seg.speaker === "speaker" ? "" : seg.speaker),
        el("span", { class: "text" }, seg.text))
    );
  }
  $("#t-meta").textContent = `${transcript.segments.length} lines by ${transcript.asr_model}. Machine speech-to-text makes mistakes, and the note can copy them.`;
}

function highlight(ids) {
  document.querySelectorAll(".seg.lit").forEach((n) => n.classList.remove("lit"));
  ids.forEach((id, i) => {
    const node = document.getElementById(`seg-${id}`);
    if (!node) return;
    node.classList.add("lit");
    if (i === 0) node.scrollIntoView({ block: "center", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
  });
}

/* Note */
function renderNote(note, metrics) {
  const box = $("#note");
  box.replaceChildren();
  for (const [key, title] of SECTIONS) {
    const items = note.sentences.filter((s) => s.section === key);
    box.append(el("h3", {}, title));
    if (!items.length) {
      box.append(el("p", { class: "empty-section" }, "Nothing stated in the consultation."));
      continue;
    }
    const list = el("ol");
    for (const s of items) {
      const linked = s.status !== "unsupported";
      const select = () => {
        document.querySelectorAll(".sent.active").forEach((n) => n.classList.remove("active"));
        li.classList.add("active");
        highlight(s.segment_ids);
      };
      const first = state.segStart[s.segment_ids[0]];
      const tagText = linked
        ? `${s.status === "weak" ? "Check, " : ""}${first === undefined ? "" : mmss(first)}`
        : STATUS_LABEL.unsupported;
      const li = el("li", {
          class: `sent ${s.status}`,
          tabindex: linked ? "0" : "-1",
          role: linked ? "button" : null,
          "aria-label": linked ? `${s.text}. ${STATUS_LABEL[s.status]}. Show source lines.` : `${s.text}. The checker found no source in the transcript.`,
          onclick: linked ? select : null,
          onkeydown: linked ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); select(); } } : null,
        },
        el("span", {}, s.text, s.status === "weak" ? el("span", { class: "why" }, weakReason(s)) : null),
        el("span", { class: `tag ${s.status}` }, tagText));
      list.append(li);
    }
    box.append(list);
  }
  const pct = Math.round((metrics?.unsupported_share ?? 0) * 100);
  $("#n-meta").textContent = `${note.sentences.length} lines, ${pct}% without a source` +
    (note.verified ? "" : ". The second check did not finish for every line, so some green lines rest on the word check alone.");
}

/* Why a line is amber, in words a reader can act on. */
function weakReason(s) {
  if (s.verdict === "contradicted") return "MedGemma reads the transcript as saying otherwise. Check the source.";
  if (s.negation_conflicts.length && s.verdict === "supported")
    return "A \u201cno\u201d nearby may belong to another question. Glance at the source.";
  if (s.negation_conflicts.length) return "The transcript may say the opposite. Check the source.";
  if (s.missing_numbers.length) return `Number not found in the transcript: ${s.missing_numbers.join(", ")}.`;
  if (s.verdict === "unclear") return "MedGemma could not confirm this from what was said.";
  return "Only partly matches what was said.";
}

const STEP_TEXT = {
  lookup_interactions: (a) => `Looked up ${a.drug_a} with ${a.drug_b} in the FDA labels`,
  check_dose: (a) => `Checked the daily dose of ${a.drug}`,
  search_guideline: (a) => `Searched the WHO antibiotic book for “${a.query ?? ""}”`,
  calculate: (a) => `Ran the ${a.name ?? ""} calculator`,
  report_flag: () => "Raised a flag",
};

function stepText(t) {
  const describe = STEP_TEXT[t.name];
  let text = describe ? describe(t.arguments || {}) : t.name;
  const err = /"error": "([^"]+)"/.exec(t.result_summary || "");
  if (err) text += `: ${err[1]}`;
  return text;
}

const DROP_TEXT = {
  citation: (n) => `${n} rejected for a missing or wrong quote`,
  rule: (n) => `${n} rejected by a checker rule`,
  second_check: (n) => `${n} dropped because the quote showed no problem`,
};

function droppedSummary(dropped) {
  const parts = Object.entries(DROP_TEXT)
    .map(([stage, text]) => [dropped.filter((d) => (d.stage || "citation") === stage).length, text])
    .filter(([n]) => n)
    .map(([n, text]) => text(n));
  return parts.length ? `; flags not shown: ${parts.join(", ")}` : "";
}

/* Plan review */
function renderReview(check) {
  const box = $("#review");
  box.replaceChildren(
    el("h2", {}, "Plan review"),
    el("p", { class: "sub" },
      "Interactions and doses from US FDA drug labels, antibiotic choices from the WHO AWaRe book. A flag is only shown when its quote matches the source word for word.")
  );
  const checked = check.checked_drugs || [];
  const unknown = check.unknown_drugs || [];
  if (!check.flags.length) {
    box.append(el("p", { class: "no-flags" },
      checked.length ? "No cited problems found in what it could check." : "Nothing in the plan was checked against a drug label."));
  }
  if (checked.length) box.append(el("p", { class: "coverage" }, `Labels read: ${checked.join(", ")}.`));
  if (unknown.length) box.append(el("p", { class: "coverage" }, `Not checked, no drug label matches this name: ${unknown.join(", ")}.`));
  for (const f of check.flags) {
    const calc = f.calculation
      ? el("p", { class: "calc" },
          `Calculated in code: ${f.calculation.inputs.dose_mg} mg × ${f.calculation.inputs.times_per_day} per day = ${f.calculation.total_daily_mg} mg/day (label maximum ${f.calculation.max_daily_mg} mg/day)`)
      : null;
    box.append(
      el("article", { class: `flag ${f.severity}` },
        el("header", {}, icon(FLAG_ICON[f.severity] || "info"), `${KIND_LABEL[f.kind]}: ${f.message}`),
        el("p", { class: "about" }, `About: ${f.plan_text}`),
        el("blockquote", {}, `“${f.citation.quote}”`),
        calc,
        el("p", { class: "src" },
          el("a", { href: f.citation.url, target: "_blank", rel: "noopener" }, f.citation.source_title),
          `. ${f.citation.licence}`))
    );
  }
  // A repeated report of a problem already flagged adds nothing for the reader.
  const shown = check.trace.filter((t) => !/already flagged/.test(t.result_summary || ""));
  box.append(
    el("details", { class: "trace" },
      el("summary", {}, `How the checker worked: ${shown.length} steps` + droppedSummary(check.dropped)),
      el("ol", {}, shown.map((t) => el("li", {}, stepText(t))),
        check.dropped.map((d) => el("li", {}, `${d.stage === "second_check" ? "Dropped" : "Rejected"}: ${d.raw.message || "flag"}: ${d.reason}`))))
  );
  refreshIcons();
}

function render(result) {
  state.result = result;
  state.segStart = Object.fromEntries(result.transcript.segments.map((g) => [g.id, g.start]));
  renderTranscript(result.transcript);
  renderNote(result.note, result.metrics);
  renderReview(result.check);
}

/* Audio playback for saved cases */
function seek(t) {
  const p = $("#player");
  if (!state.caseId || $("#play-btn").hidden) return;
  if (!p.src) p.src = `/api/demos/${state.caseId}/audio`;
  p.currentTime = t;
  p.play();
}

async function loadCase(id) {
  setStatus("Loading saved consultation…");
  const res = await fetch(`/api/demos/${encodeURIComponent(id)}`);
  if (!res.ok) return setStatus("Could not load that consultation.", true);
  const c = await res.json();
  state.caseId = id;
  render(c.result);
  const p = $("#player");
  p.removeAttribute("src");
  $("#play-btn").hidden = !c.has_audio;
  setStatus(c.summary || "");
}

/* Live runs */
async function poll(jobId) {
  const started = Date.now();
  for (;;) {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) throw new Error("lost track of the job");
    const job = await res.json();
    if (job.status === "done") return job.result;
    if (job.status === "error") throw new Error(job.error);
    const elapsed = mmss((Date.now() - started) / 1000);
    // Measured 24 Dec 2026: MedGemma cold start 2 to 5.5 min; a warm run took 59 s with the second checks (25 Dec).
    setStatus(`Working: ${job.stage} (${elapsed}). After an idle spell the first run can take up to 5 minutes while the GPUs start.`);
    await new Promise((r) => setTimeout(r, POLL_MS));
  }
}

async function submitAudio(blob, filename) {
  const form = new FormData();
  form.append("audio", blob, filename);
  form.append("asr", $("#asr-select").value);
  busy(true);
  try {
    setStatus("Uploading…");
    const res = await fetch("/api/jobs", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    const { job_id } = await res.json();
    const result = await poll(job_id);
    state.caseId = null;
    $("#play-btn").hidden = true;
    render(result);
    setStatus("Done. Click any note line to see where it came from.");
  } catch (e) {
    setStatus(`Run failed: ${e.message}`, true);
  } finally {
    busy(false);
  }
}

function busy(on) {
  for (const id of ["#record-btn", "#file-input", "#demo-select"]) $(id).disabled = on;
}

async function toggleRecord() {
  const btn = $("#record-btn");
  if (state.recorder) {
    state.recorder.stop();
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    return setStatus("Microphone access was blocked. Allow it in the browser to record.", true);
  }
  const rec = new MediaRecorder(stream);
  state.chunks = [];
  rec.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  rec.onstop = () => {
    stream.getTracks().forEach((t) => t.stop());
    state.recorder = null;
    btn.setAttribute("aria-pressed", "false");
    btn.querySelector("span").textContent = "Record";
    submitAudio(new Blob(state.chunks, { type: rec.mimeType }), "recording.webm");
  };
  rec.start();
  state.recorder = rec;
  btn.setAttribute("aria-pressed", "true");
  btn.querySelector("span").textContent = "Stop and process";
  setStatus("Recording. Press stop when the consultation ends.");
}

async function init() {
  refreshIcons();
  $("#record-btn").addEventListener("click", toggleRecord);
  $("#file-input").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) submitAudio(f, f.name);
    e.target.value = "";
  });
  $("#play-btn").addEventListener("click", () => {
    const p = $("#player");
    if (!p.src) p.src = `/api/demos/${state.caseId}/audio`;
    p.paused ? p.play() : p.pause();
  });
  const playLabel = (playing) => {
    $("#play-btn").replaceChildren(el("i", { "data-lucide": playing ? "pause" : "play", "aria-hidden": "true" }),
      playing ? "Pause recording" : "Play recording");
    refreshIcons();
  };
  $("#player").addEventListener("play", () => playLabel(true));
  $("#player").addEventListener("pause", () => playLabel(false));
  $("#demo-select").addEventListener("change", (e) => loadCase(e.target.value));

  const res = await fetch("/api/demos");
  const demos = res.ok ? await res.json() : [];
  const sel = $("#demo-select");
  sel.replaceChildren(...demos.map((d) => el("option", { value: d.id }, d.title)));
  if (demos.length) {
    loadCase(demos[0].id);
  } else {
    $("#transcript").replaceChildren(el("p", { class: "placeholder" }, "Upload or record a consultation to start."));
  }
}

init();
