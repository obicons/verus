const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/m/.claude/skills/synced/a67e0814-6c43-4351-8967-0cc98847afd9_99933b41-c670-497d-96ef-4ea451aac7a1/pptx/scripts/apply_theme.js");

const OUT = process.argv[2];
const THEME = {
  name: "SWaT Teal",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1B2A33", lt1: "FFFFFF", dk2: "0B3C49", lt2: "EEF4F4",
    accent1: "1B7F79", accent2: "E8A33D", accent3: "8A9EA5", accent4: "C8553D",
    accent5: "CFE5E2", accent6: "3E6A75", hlink: "1B7F79", folHlink: "6C8A93",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.33 x 7.5
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Worst-case cost under partial monitoring: SWaT";
const C = pres.SchemeColor;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.2, w: 11.7, h: 1.6,
        fontSize: 44, bold: true, color: C.background1, valign: "bottom", align: "left" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.0, w: 11.7, h: 1.2,
        fontSize: 20, color: C.accent5, valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 0.35, w: 12.1, h: 0.85,
        fontSize: 36, bold: true, color: C.text2, valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "Worst-case cost under partial monitoring · SWaT",
        options: { x: 0.6, y: 7.0, w: 8, h: 0.3, fontSize: 10, color: C.accent3, margin: 0 } } },
  ],
  slideNumber: { x: 12.2, y: 7.0, w: 0.5, h: 0.3, fontSize: 10, color: C.accent3, align: "right" },
});

// ---------------------------------------------------------------- helpers
function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top", margin: 0 }, o));
}
function card(slide, name, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: name, x, y, w, h, rectRadius: 0.12,
    fill: { color: fill || C.background2 }, line: { color: fill || C.background2 } });
}
function line(slide, name, x1, y1, x2, y2, color, width, dash) {
  slide.addShape(pres.shapes.LINE, { objectName: name,
    x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.abs(x2 - x1) || 0.001, h: Math.abs(y2 - y1) || 0.001,
    flipH: (x2 - x1) * (y2 - y1) < 0, line: { color, width: width || 2.5, dashType: dash || "solid" } });
}
function arrow(slide, name, x1, y, x2, color) {
  slide.addShape(pres.shapes.LINE, { objectName: name, x: x1, y, w: x2 - x1, h: 0.001,
    line: { color, width: 2, endArrowType: "triangle" } });
}


// Named optimizations, shown as tags above the title wherever they are used.
const OPT = {
  sep: { label: "Physical-limit separation", color: C.accent1 },
  dec: { label: "Component decomposition", color: C.text2 },
};
function tags(slide, keys) {
  let x = 0.6;
  keys.forEach((k) => {
    const w = 0.5 + OPT[k].label.length * 0.085;
    slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { objectName: `tag ${k}`, x, y: 0.1, w, h: 0.3, rectRadius: 0.15, fill: { color: OPT[k].color }, line: { color: OPT[k].color } });
    text(slide, OPT[k].label, { objectName: `tag ${k} label`, x, y: 0.1, w, h: 0.3, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    x += w + 0.15;
  });
}

// The stage dependency graph: a bow-tie of two triangles sharing stage 3, plus isolated 6.
const EDGES = [[1, 2], [1, 3], [2, 3], [3, 4], [3, 5], [4, 5]];
function graph(slide, ox, oy, s, opts) {
  opts = opts || {};
  const P = { 1: [0, 0], 2: [0, 2], 3: [1.7, 1], 4: [3.4, 0], 5: [3.4, 2], 6: [4.9, 1] };
  const pos = (n) => [ox + P[n][0] * s, oy + P[n][1] * s];
  const R = 0.32 * Math.max(s, 0.85);
  const off = opts.off || [];
  const group = opts.group || {};
  for (const [a, b] of EDGES) {
    const [x1, y1] = pos(a), [x2, y2] = pos(b);
    const cut = off.includes(a) || off.includes(b);
    line(slide, `edge ${a}-${b}`, x1, y1, x2, y2, cut ? HEX.accent5 : HEX.accent6, cut ? 1.5 : 2.5, cut ? "dash" : "solid");
  }
  for (const n of [1, 2, 3, 4, 5, 6]) {
    const [x, y] = pos(n);
    const isOff = off.includes(n);
    const fill = isOff ? C.background2 : (group[n] || C.accent1);
    slide.addShape(pres.shapes.OVAL, { objectName: `stage ${n}`, x: x - R, y: y - R, w: 2 * R, h: 2 * R,
      fill: { color: fill }, line: { color: isOff ? C.accent3 : fill, width: 1.5, dashType: isOff ? "dash" : "solid" } });
    text(slide, String(n), { objectName: `stage ${n} label`, x: x - R, y: y - R, w: 2 * R, h: 2 * R,
      align: "center", valign: "middle", fontSize: 18, bold: true, color: isOff ? C.accent3 : C.background1 });
  }
}

// ================================================================ slides
pres.addSection({ title: "Introduction" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
s.addText("Worst-case cost under partial monitoring", { placeholder: "title" });
s.addText("One STL monitor per PLC on the SWaT water-treatment testbed: what can a subset of monitors let through?", { placeholder: "body" });
s.addNotes("The question: if only some of SWaT's six PLC monitors are active, what is the worst cost an undetected behavior can cause? Naively that is one reachability analysis per subset of monitors. This deck shows how a dependency analysis cuts that number, and what the analysis already tells us about SWaT.");

// ---- SWaT in brief
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("SWaT: a six-stage water-treatment testbed", { placeholder: "title" });
const stages = [
  ["P1", "Raw water", "Inlet valve MV101 fills tank T101; P101/P102 transfer water on"],
  ["P2", "Chemical dosing", "MV201 feeds T301; HCl, NaOCl and NaCl are dosed into the stream"],
  ["P3", "Ultrafiltration", "Tank T301 feeds the UF unit, with a backwash every ~30 min"],
  ["P4", "Dechlorination", "Tank T401 feeds a UV dechlorinator and NaHSO₃ dosing"],
  ["P5", "Reverse osmosis", "RO pumps P501/P502 produce permeate and reject"],
  ["P6", "Backwash", "P602 backwashes the UF membrane"],
];
const cw = 1.85, gap = 0.2, x0 = 0.6, cy = 1.55, ch = 2.55;
stages.forEach(([id, name, desc], i) => {
  const x = x0 + i * (cw + gap);
  card(s, `stage card ${id}`, x, cy, cw, ch, i % 2 ? C.background2 : C.accent5);
  text(s, id, { objectName: `stage id ${id}`, x: x + 0.15, y: cy + 0.15, w: cw - 0.3, h: 0.45, fontSize: 22, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, name, { objectName: `stage name ${id}`, x: x + 0.15, y: cy + 0.62, w: cw - 0.3, h: 0.5, fontSize: 15, bold: true, color: C.text2 });
  text(s, desc, { objectName: `stage desc ${id}`, x: x + 0.15, y: cy + 1.15, w: cw - 0.3, h: 1.3, fontSize: 12, color: C.text1 });
  if (i < 5) arrow(s, `flow ${i}`, x + cw + 0.02, cy + ch / 2, x + cw + gap - 0.02, HEX.accent6);
});
const stats = [["6", "stages, one PLC each"], ["51", "sensors and actuators"], ["1 Hz", "logged, 11 days (7 normal, 4 with attacks)"], ["3", "buffer tanks: T101, T301, T401"]];
stats.forEach(([big, lab], i) => {
  const x = 0.6 + i * 3.1;
  text(s, big, { objectName: `stat ${i}`, x, y: 4.55, w: 2.9, h: 0.95, fontSize: 48, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
  text(s, lab, { objectName: `stat label ${i}`, x, y: 5.5, w: 2.9, h: 0.6, fontSize: 14, color: C.text1 });
});
text(s, "iTrust, Singapore University of Technology and Design (Mathur & Tippenhauer, CySWater 2016)",
  { objectName: "source", x: 0.6, y: 6.45, w: 12.1, h: 0.3, fontSize: 11, italic: true, color: C.accent3 });
s.addNotes("SWaT is a scaled-down, fully operational water-treatment plant built for security research. Water flows through six stages; each is controlled by its own PLC. The three buffer tanks are where the stages couple, and where the safety costs (overflow, dry-running) live. The public dataset logs all 51 tags at 1 Hz.");

// ---- Our model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Introduction" });
s.addText("A simulatable SWaT model with STL requirements", { placeholder: "title" });
const modelRows = [
  ["SysML v2, run in CLARITY", "All 51 tags; the PLC logic is written out explicitly, reconstructed from the operating data"],
  ["25 behavior requirements in STL", "Per stage: response deadlines, holds, sequencing (e.g. rinse before filtration)"],
  ["3 safety requirements = cost", "Tank overflow, pump dry-running, UF dead-heading: 7 cost terms in all"],
];
modelRows.forEach(([h, d], i) => {
  const y = 1.55 + i * 1.5;
  s.addShape(pres.shapes.OVAL, { objectName: `model dot ${i}`, x: 0.6, y: y + 0.05, w: 0.5, h: 0.5, fill: { color: C.accent1 }, line: { color: C.accent1 } });
  text(s, String(i + 1), { objectName: `model num ${i}`, x: 0.6, y: y + 0.05, w: 0.5, h: 0.5, align: "center", valign: "middle", bold: true, color: C.background1, fontSize: 16 });
  text(s, h, { objectName: `model head ${i}`, x: 1.35, y, w: 5.3, h: 0.45, fontSize: 18, bold: true, color: C.text2 });
  text(s, d, { objectName: `model desc ${i}`, x: 1.35, y: y + 0.5, w: 5.3, h: 0.8, fontSize: 14 });
});
s.addChart(pres.charts.BAR, [
  { name: "Recorded", labels: ["MV101", "P101", "P302", "P602"], values: [4175, 4175, 1904, 4175] },
  { name: "Simulated", labels: ["MV101", "P101", "P302", "P602"], values: [4180, 4185, 1954, 4171] },
], {
  objectName: "cycle period chart", x: 7.1, y: 1.4, w: 5.6, h: 4.6, barDir: "col", barGapWidthPct: 60,
  chartColors: [HEX.accent3, HEX.accent1], showTitle: true, title: "Cycle period over 24 h of normal operation (s)",
  titleFontSize: 14, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 10, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt",
  catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.folHlink, catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt",
  catAxisLabelFontSize: 12, valAxisLabelFontSize: 10, valGridLine: { color: "E3EAEA", size: 0.5 }, catGridLine: { style: "none" },
  showLegend: true, legendPos: "b", legendFontSize: 12, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
});
text(s, "Closed-loop simulation matches the record within 0.1–2.6% per cycle; the actuator switch counts match exactly",
  { objectName: "fit caption", x: 7.1, y: 6.1, w: 5.6, h: 0.6, fontSize: 12, italic: true, color: C.accent6 });
s.addNotes("The model is SysML v2, simulated with the CLARITY pipeline. Initial conditions come from the dataset. On a 24-hour window of normal operation the simulated cycle periods are within 0.1 to 2.6 percent of the record, and the switch counts match exactly (21/21/42/21). The STL requirements describe behavior; the safety requirements become the cost.");

pres.addSection({ title: "Problem" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Problem" });
s.addText("The question: what can happen undetected?", { placeholder: "title" });
card(s, "formula card", 0.6, 1.5, 12.1, 2.15, C.background2);
s.addText([
  { text: "W(M) = sup { J(x) : (x, q) obeys the plant dynamics and satisfies φ", options: {} },
  { text: "i", options: { subscript: true } },
  { text: " for every monitored stage i ∈ M }", options: {} },
], { isTextBox: true, objectName: "formula", x: 0.9, y: 1.58, w: 11.5, h: 1.05, fontSize: 22, color: C.text2, valign: "middle", align: "center", margin: 0, fontFace: THEME.headFontFace });
text(s, [
  { text: "M ⊆ {1, …, 6}: ", options: { bold: true, color: C.accent1 } },
  { text: "the set of stages whose monitors are active; the other stages are unmonitored", options: { breakLine: true } },
  { text: "J(x): ", options: { bold: true, color: C.accent1 } },
  { text: "the cost of a run: the sum, over the 7 safety cost terms (tank overflow, pump dry-running, UF dead-heading), of each term’s worst violation over time; 0 for a safe run", options: {} },
], { objectName: "M and J definitions", x: 0.9, y: 2.65, w: 11.5, h: 0.9, fontSize: 14, color: C.text1, valign: "top", paraSpaceAfter: 4 });
const cols = [
  ["One monitor per PLC", "Monitor i sees the sensors and actuators PLC i reads and writes, and checks that stage's STL requirements φᵢ"],
  ["Monitored stage", "Any switching that satisfies φᵢ, i.e. any controller the monitor would not flag"],
  ["Unmonitored stage", "Arbitrary switching, limited only by the physics: valve travel, pump capacity"],
];
cols.forEach(([h, d], i) => {
  const x = 0.6 + i * 2.75;
  text(s, h, { objectName: `def head ${i}`, x, y: 3.95, w: 2.55, h: 0.45, fontSize: 17, bold: true, color: C.accent1 });
  text(s, d, { objectName: `def desc ${i}`, x, y: 4.45, w: 2.55, h: 2.2, fontSize: 14 });
});
card(s, "naive card", 9.0, 3.9, 3.7, 2.75, C.text2);
text(s, "64", { objectName: "naive number", x: 9.2, y: 3.95, w: 3.3, h: 1.3, fontSize: 72, bold: true, color: C.accent2, fontFace: THEME.headFontFace, align: "center" });
text(s, "monitor subsets M, so 2⁶ = 64 reachability analyses, each on the whole plant", { objectName: "naive label", x: 9.3, y: 5.3, w: 3.1, h: 1.2, fontSize: 14, color: C.background1, align: "center" });
s.addNotes("For every subset M of active monitors we want W(M), the worst cost over behaviors no active monitor flags. Monitored stages can be any controller that satisfies their requirements; unmonitored stages switch arbitrarily. Naively that is 64 reachability analyses over the full hybrid model.");

pres.addSection({ title: "Reduction" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Reduction" });
s.addText("One safe reduction: stage 6 never matters", { placeholder: "title" });
text(s, [
  { text: "Stage 6’s pumps (P601–P603) drive no tank, so stage 6 is a driver of no cost term.", options: { bullet: true, breakLine: true } },
  { text: "No other stage’s requirement reads stage 6’s signals, and φ₆ can always be met by keeping P602 off.", options: { bullet: true, breakLine: true } },
  { text: "So switching monitor 6 on or off never changes any run’s cost: W(M ∪ {6}) = W(M).", options: { bullet: true, breakLine: true } },
  { text: "Each of the 32 configurations with stage 6 is a copy of one without it, e.g. W({1,3,6}) = W({1,3}).", options: { bullet: true } },
], { objectName: "step1 body", x: 0.6, y: 1.55, w: 6.2, h: 2.6, fontSize: 16, paraSpaceAfter: 10 });
card(s, "step1 stat card", 0.6, 4.45, 6.2, 1.75, C.background2);
text(s, "64 → 32", { objectName: "step1 stat", x: 0.8, y: 4.55, w: 3.0, h: 1.0, fontSize: 48, bold: true, color: C.accent1, fontFace: THEME.headFontFace });
text(s, "reachability analyses: one per subset of stages 1–5", { objectName: "step1 stat label", x: 3.9, y: 4.65, w: 2.7, h: 1.4, fontSize: 14, valign: "middle" });
graph(s, 7.4, 2.2, 1.0, { group: { 6: C.accent2 } });
text(s, "Stage 6 (amber) is coupled to no other stage in the model", { objectName: "step1 caption", x: 7.0, y: 5.2, w: 5.7, h: 0.4, fontSize: 14, italic: true, color: C.accent6, align: "center" });
s.addNotes("Stage 6 only drives P601-P603, which feed no tank in the model, and no other stage's requirement reads its signals. Its own requirements are met by keeping P602 off. So monitor 6 can never change W, and the 64 configurations halve to the 32 subsets of stages 1 to 5. This needs no assumption about how the cost terms combine.");

// ---- Choosing monitors: a Stackelberg game
pres.addSection({ title: "Selection" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Selection" });
s.addText("Choosing monitors: a Stackelberg game", { placeholder: "title" });
card(s, "game rules card", 0.6, 1.45, 6.0, 1.75, C.background2);
text(s, [
  { text: "Defender: ", options: { bold: true, color: C.accent1, bullet: true } },
  { text: "commits to a mix p over sets M of k monitors.", options: { breakLine: true } },
  { text: "Attacker: ", options: { bold: true, color: C.accent1, bullet: true } },
  { text: "knows p but not the deployed M; commits to one run.", options: { breakLine: true } },
  { text: "Detection: ", options: { bold: true, color: C.accent1, bullet: true } },
  { text: "a run that violates a deployed monitor’s requirement costs 0.", options: {} },
], { objectName: "game rules", x: 0.8, y: 1.6, w: 5.6, h: 1.5, fontSize: 14, paraSpaceAfter: 4, valign: "middle" });

card(s, "game value card", 0.6, 3.4, 6.0, 1.55, C.text2);
text(s, "V(p) = max over A of  Pₚ(M ∩ A = ∅) · W(Ā)", { objectName: "game value", x: 0.8, y: 3.52, w: 5.6, h: 0.5, fontSize: 20, bold: true, color: C.background1 });
text(s, "A: stages whose requirements the run violates; Ā: all other stages. The defender minimises V(p): a linear program with at most 10 variables.",
  { objectName: "game value caption", x: 0.8, y: 4.08, w: 5.6, h: 0.75, fontSize: 13, color: C.accent5 });

card(s, "game intervals card", 0.6, 5.15, 6.0, 1.6, C.background2);
text(s, [
  { text: "With intervals [L, U] on each W", options: { bold: true, color: C.accent1, breakLine: true } },
  { text: "Solve with U: a mix p", options: { bullet: true } },
  { text: "U", options: { subscript: true } },
  { text: " whose value is guaranteed ≤ z", options: {} },
  { text: "U", options: { subscript: true } },
  { text: ".", options: { breakLine: true } },
  { text: "Solve with L: z", options: { bullet: true } },
  { text: "L", options: { subscript: true } },
  { text: "; no mix does better.", options: { breakLine: true } },
  { text: "Refine W(Ā) only for plans tight at p", options: { bullet: true } },
  { text: "U", options: { subscript: true } },
  { text: ".", options: {} },
], { objectName: "game intervals", x: 0.8, y: 5.25, w: 5.6, h: 1.4, fontSize: 14, paraSpaceAfter: 2 });

text(s, "Only some W values matter", { objectName: "game prune head", x: 6.9, y: 1.45, w: 5.8, h: 0.4, fontSize: 18, bold: true, color: C.text2 });
text(s, "Violating more than 5 − k stages always hits a monitor, so those plans are worth 0.",
  { objectName: "game prune caption", x: 6.9, y: 1.9, w: 5.8, h: 0.55, fontSize: 14 });
const th = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } });
s.addTable([
  [th("k"), th("Attacker plans that matter"), th("W values needed (of 32)")],
  ["1", "31", "31"], ["2", "26", "26"],
  [{ text: "3", options: { bold: true } }, { text: "16", options: { bold: true } }, { text: "16", options: { bold: true } }],
  ["4", "6", "6"],
], { objectName: "game prune table", x: 6.9, y: 2.55, w: 5.8, colW: [0.8, 2.5, 2.5], fontSize: 14, color: HEX.dk1, valign: "middle", align: "center",
  border: { type: "solid", pt: 0.5, color: "D5E0E0" }, fill: { color: HEX.lt1 }, rowH: 0.4 });

card(s, "game floor card", 6.9, 4.85, 5.8, 1.9, C.background2);
text(s, [
  { text: "A floor no mix can beat", options: { bold: true, color: C.accent4, breakLine: true } },
  { text: "The compliant plan A = ∅ is never detected, so V(p) is at least W with every monitor deployed.", options: { breakLine: true } },
  { text: "That floor is positive: T301 overflows to 1207.5 mm with all 25 requirements holding.", options: {} },
], { objectName: "game floor", x: 7.1, y: 5.0, w: 5.4, h: 1.65, fontSize: 14, paraSpaceAfter: 6 });
s.addNotes("Monitors always work when deployed; the attacker knows the defender's mix but not the realised monitor set, and detection costs 0. Grouping attacker runs by the set A of violated requirements, the best run is worth W of the complement of A, and it counts only if no deployed monitor is in A. The defender's best mix is a small linear program. Plans violating more than 5 - k stages are always caught, so only some W values are needed: 16 for k = 3. The compliant plan is never caught, so W with all monitors is a floor; the T301 witness shows it is positive. With interval bounds, solving with the upper bounds gives a mix with a guarantee, solving with the lower bounds gives the best any mix could do, and the plans tight at the solution say which W values to refine.");

pres.addSection({ title: "Findings" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Findings" });
s.addText("What we already know about each cost term", { placeholder: "title" });
const hdr = (t) => ({ text: t, options: { bold: true, color: HEX.lt1, fill: { color: HEX.dk2 } } });
const tag = (t, color) => ({ text: t, options: { bold: true, color } });
s.addTable([
  [hdr("Cost term"), hdr("Result"), hdr("Why"), hdr("Evidence")],
  ["T101 overflow, dry-run", tag("Safe once monitor 1 is active", HEX.accent1), "“Inlet Holds” stops MV101 chattering; L101 stays at about 487–810 mm", "Hand proof"],
  ["T301 overflow", tag("Reachable with all six monitors active", HEX.accent4), "Stop deadlines without holds allow chattering: pump off 1 s in 6", "Simulated: 1207.5 mm, all 25 requirements hold"],
  ["T301 dry-run", tag("Unreachable once monitors 1 and 2 are active", HEX.accent1), "“Transfer Runs Until” is a hold, and MV201 must open within 12 s", "Hand proof"],
  ["T401 overflow", tag("Capped near 1007 mm once monitor 3 is active", HEX.accent1), "Each forced stop triggers a 30 s rinse with MV302 shut", "Hand proof"],
  ["UF dead-heading", tag("Unconstrained", HEX.accent4), "MV304 appears in no requirement", "Immediate"],
], { objectName: "findings table", x: 0.6, y: 1.45, w: 12.1, colW: [2.3, 3.3, 4.0, 2.5], fontSize: 13, color: HEX.dk1, valign: "middle",
  border: { type: "solid", pt: 0.5, color: "D5E0E0" }, fill: { color: HEX.lt1 }, rowH: [0.45, 0.8, 0.8, 0.8, 0.8, 0.6] });
text(s, "The requirements as written do not imply safety: they leave holds, MV304 and low-level stops out of the requirements.",
  { objectName: "findings takeaway", x: 0.6, y: 6.1, w: 12.1, h: 0.5, fontSize: 15, bold: true, color: C.text2 });
s.addNotes("These come from earlier per-cost hand analysis. Only the T301 overflow has been simulated: a run where every behavior requirement holds and T301 still reaches 1207.5 mm. The others are hand derivations and should be checked once the automated pipeline exists.");

s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Findings" });
s.addText("Next steps", { placeholder: "title" });
s.addText([
  { text: "Build the game solver: witness search for lower bounds now, sound upper bounds as a plug-in", options: { bullet: true, breakLine: true } },
  { text: "Find upper bounds tight enough to fix the mix: invariants, monitor automata, monotonicity", options: { bullet: true, breakLine: true } },
  { text: "Strengthen φ (holds, MV304, low-level stops) and model flow saturation at empty tanks", options: { bullet: true } },
], { isTextBox: true, objectName: "next steps", x: 0.8, y: 4.0, w: 11.7, h: 2.4, fontSize: 18, color: C.background1, paraSpaceAfter: 10, valign: "top" });
s.addNotes("Choosing the monitor mix needs bounds only on the W values of the attacker plans that are tight at the solution. Lower bounds can be built now on the simulator; the open problem is sound upper bounds tight enough to fix the mix.");

(async () => {
  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("wrote", OUT);
})();
