import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const root = "D:/Codex/WorldCup-Performance";
const outputDir = path.join(root, "outputs", "world-cup-2026");
const outputPath = path.join(outputDir, "World_Cup_2026_Sports_Analytics.xlsx");

function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/);
  const headers = lines[0].split(",");
  return lines.slice(1).map((line) => {
    const values = line.split(",");
    return Object.fromEntries(headers.map((h, i) => [h, values[i] ?? ""]));
  });
}

const trainRaw = parseCsv(await fs.readFile(path.join(root, "train.csv"), "utf8"));
const testRaw = parseCsv(await fs.readFile(path.join(root, "test.csv"), "utf8"));
const targets = ["quarter_finalist", "semi_finalist", "finalist", "winner"];
const stageCounts = { quarter_finalist: 8, semi_finalist: 4, finalist: 2, winner: 1 };
const continents = [...new Set([...trainRaw, ...testRaw].map((r) => r.continent))].sort();

function n(value) {
  return value === "" || value == null ? null : Number(value);
}

function featureObject(r, marketMedian) {
  const wins = n(r.wins_last_4y) ?? 0;
  const losses = n(r.losses_last_4y) ?? 0;
  const draws = n(r.draws_last_4y) ?? 0;
  const matches = Math.max(1, wins + losses + draws);
  const gf = n(r.goals_scored_last_4y) ?? 0;
  const ga = n(r.goals_received_last_4y) ?? 0;
  const market = n(r.squad_total_market_value_eur);
  const parts = n(r.world_cup_participations_before) ?? 0;
  const groups = n(r.groups_passed_before) ?? 0;
  return {
    is_host: n(r.is_host) ?? 0,
    goals_for_per_match: gf / matches,
    goals_against_per_match: ga / matches,
    goal_difference_per_match: (gf - ga) / matches,
    win_rate: wins / matches,
    loss_rate: losses / matches,
    log_market_value: Math.log1p(market ?? marketMedian),
    market_value_missing: market == null ? 1 : 0,
    fifa_rank_strength: 1 / Math.sqrt(Math.max(1, n(r.fifa_rank_pre_tournament) ?? 100)),
    fifa_points: n(r.fifa_points_pre_tournament) ?? 0,
    age: n(r.squad_avg_age) ?? 27,
    age_prime_distance: Math.abs((n(r.squad_avg_age) ?? 27) - 27.3),
    titles: n(r.world_cup_titles_before) ?? 0,
    participations: parts,
    group_conversion: groups / Math.max(1, parts),
    quarterfinal_history: n(r.quarterfinals_before) ?? 0,
    semifinal_history: n(r.semifinals_before) ?? 0,
    final_history: n(r.finals_before) ?? 0,
    ...Object.fromEntries(continents.map((c) => [`continent_${c}`, r.continent === c ? 1 : 0])),
  };
}

function median(values) {
  const a = values.filter((v) => v != null && Number.isFinite(v)).sort((x, y) => x - y);
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

function buildMatrix(rows, referenceRows = rows) {
  const marketMedian = median(referenceRows.map((r) => n(r.squad_total_market_value_eur)));
  const objects = rows.map((r) => featureObject(r, marketMedian));
  const referenceObjects = referenceRows.map((r) => featureObject(r, marketMedian));
  const names = Object.keys(objects[0]);
  const means = names.map((name) => referenceObjects.reduce((s, o) => s + o[name], 0) / referenceObjects.length);
  const sds = names.map((name, j) => {
    const variance = referenceObjects.reduce((s, o) => s + (o[name] - means[j]) ** 2, 0) / referenceObjects.length;
    return Math.sqrt(variance) || 1;
  });
  const X = objects.map((o) => [1, ...names.map((name, j) => (o[name] - means[j]) / sds[j])]);
  return { X, names: ["Intercept", ...names] };
}

function sigmoid(z) {
  if (z >= 0) return 1 / (1 + Math.exp(-Math.min(z, 35)));
  const e = Math.exp(Math.max(z, -35));
  return e / (1 + e);
}

function solve(A, b) {
  const nRows = A.length;
  const M = A.map((row, i) => [...row, b[i]]);
  for (let col = 0; col < nRows; col++) {
    let pivot = col;
    for (let r = col + 1; r < nRows; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];
    const denom = Math.abs(M[col][col]) < 1e-10 ? 1e-10 : M[col][col];
    for (let c = col; c <= nRows; c++) M[col][c] /= denom;
    for (let r = 0; r < nRows; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let c = col; c <= nRows; c++) M[r][c] -= f * M[col][c];
    }
  }
  return M.map((row) => row[nRows]);
}

function fitLogistic(X, y, lambda) {
  const rows = X.length;
  const cols = X[0].length;
  const positives = y.reduce((s, v) => s + v, 0);
  const posWeight = rows / (2 * Math.max(1, positives));
  const negWeight = rows / (2 * Math.max(1, rows - positives));
  let beta = Array(cols).fill(0);
  beta[0] = Math.log((positives + 0.5) / (rows - positives + 0.5));
  for (let iter = 0; iter < 35; iter++) {
    const gradient = Array(cols).fill(0);
    const hessian = Array.from({ length: cols }, () => Array(cols).fill(0));
    for (let i = 0; i < rows; i++) {
      const eta = X[i].reduce((s, x, j) => s + x * beta[j], 0);
      const p = sigmoid(eta);
      const classWeight = y[i] ? posWeight : negWeight;
      const curvature = classWeight * Math.max(1e-5, p * (1 - p));
      for (let j = 0; j < cols; j++) {
        gradient[j] += classWeight * X[i][j] * (p - y[i]);
        for (let k = 0; k < cols; k++) hessian[j][k] += curvature * X[i][j] * X[i][k];
      }
    }
    for (let j = 1; j < cols; j++) {
      gradient[j] += lambda * beta[j];
      hessian[j][j] += lambda;
    }
    hessian[0][0] += 1e-7;
    const step = solve(hessian, gradient);
    beta = beta.map((v, j) => v - step[j]);
    if (Math.max(...step.map(Math.abs)) < 1e-6) break;
  }
  return beta;
}

function predictScores(X, beta) {
  return X.map((row) => row.reduce((s, x, j) => s + x * beta[j], 0));
}

function auc(y, score) {
  let wins = 0;
  let pairs = 0;
  for (let i = 0; i < y.length; i++) {
    if (!y[i]) continue;
    for (let j = 0; j < y.length; j++) {
      if (y[j]) continue;
      pairs++;
      if (score[i] > score[j]) wins += 1;
      else if (score[i] === score[j]) wins += 0.5;
    }
  }
  return pairs ? wins / pairs : 0.5;
}

function precisionAtK(y, score, k) {
  const order = score.map((s, i) => [s, i]).sort((a, b) => b[0] - a[0]).slice(0, k);
  return order.reduce((s, [, i]) => s + y[i], 0) / k;
}

function calibrateToCount(scores, expectedCount) {
  let lo = -Math.max(...scores) - 50;
  let hi = -Math.min(...scores) + 50;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    const total = scores.reduce((s, v) => s + sigmoid(v + mid), 0);
    if (total > expectedCount) hi = mid;
    else lo = mid;
  }
  const shift = (lo + hi) / 2;
  return scores.map((v) => sigmoid(v + shift));
}

function calibrateConditional(baseProbabilities, scores, expectedCount) {
  let lo = -Math.max(...scores) - 50;
  let hi = -Math.min(...scores) + 50;
  for (let i = 0; i < 100; i++) {
    const mid = (lo + hi) / 2;
    const total = scores.reduce((s, v, idx) => s + baseProbabilities[idx] * sigmoid(v + mid), 0);
    if (total > expectedCount) hi = mid;
    else lo = mid;
  }
  const shift = (lo + hi) / 2;
  return scores.map((v, idx) => baseProbabilities[idx] * sigmoid(v + shift));
}

function standardizeScores(scores, temperature = 1) {
  const mean = scores.reduce((s, v) => s + v, 0) / scores.length;
  const sd = Math.sqrt(scores.reduce((s, v) => s + (v - mean) ** 2, 0) / scores.length) || 1;
  return scores.map((v) => (v - mean) / (sd * temperature));
}

const editions = [...new Set(trainRaw.map((r) => Number(r.version)))].sort();
const lambdas = [0.25, 0.5, 1, 2, 4, 8];
const validation = {};
const fitted = {};

for (const target of targets) {
  let best = null;
  for (const lambda of lambdas) {
    const foldPrecisions = [];
    const allY = [];
    const allScores = [];
    for (const edition of editions) {
      const fitRows = trainRaw.filter((r) => Number(r.version) !== edition);
      const valRows = trainRaw.filter((r) => Number(r.version) === edition);
      const { X: fitX } = buildMatrix(fitRows, fitRows);
      const { X: valX } = buildMatrix(valRows, fitRows);
      const fitY = fitRows.map((r) => Number(r[target]));
      const valY = valRows.map((r) => Number(r[target]));
      const beta = fitLogistic(fitX, fitY, lambda);
      const scores = predictScores(valX, beta);
      foldPrecisions.push(precisionAtK(valY, scores, stageCounts[target]));
      allY.push(...valY);
      allScores.push(...scores);
    }
    const meanPrecision = foldPrecisions.reduce((s, v) => s + v, 0) / foldPrecisions.length;
    const modelAuc = auc(allY, allScores);
    const selectionScore = meanPrecision + 0.08 * modelAuc;
    if (!best || selectionScore > best.selectionScore) {
      best = { lambda, meanPrecision, auc: modelAuc, selectionScore };
    }
  }
  validation[target] = best;
  const { X: trainX, names } = buildMatrix(trainRaw, trainRaw);
  const { X: testX } = buildMatrix(testRaw, trainRaw);
  const beta = fitLogistic(trainX, trainRaw.map((r) => Number(r[target])), best.lambda);
  const scores = predictScores(testX, beta);
  fitted[target] = { beta, names, scores, probabilities: calibrateToCount(scores, stageCounts[target]) };
}

const stageProbabilities = {};
stageProbabilities.quarter_finalist = calibrateToCount(standardizeScores(fitted.quarter_finalist.scores, 1.2), 8);
stageProbabilities.semi_finalist = calibrateConditional(
  stageProbabilities.quarter_finalist,
  standardizeScores(fitted.semi_finalist.scores, 1.5),
  4,
);
stageProbabilities.finalist = calibrateConditional(
  stageProbabilities.semi_finalist,
  standardizeScores(fitted.finalist.scores, 2),
  2,
);
stageProbabilities.winner = calibrateConditional(
  stageProbabilities.finalist,
  standardizeScores(fitted.winner.scores, 2.5),
  1,
);

const predictions = testRaw.map((r, i) => ({
  team: r.team,
  continent: r.continent,
  fifaRank: Number(r.fifa_rank_pre_tournament),
  marketValue: Number(r.squad_total_market_value_eur),
  qfProb: stageProbabilities.quarter_finalist[i],
  sfProb: stageProbabilities.semi_finalist[i],
  finalProb: stageProbabilities.finalist[i],
  winProb: stageProbabilities.winner[i],
}));

for (const p of predictions) {
  p.powerScore = 100 * (0.42 * p.qfProb + 0.28 * p.sfProb + 0.18 * p.finalProb + 0.12 * p.winProb);
}

const qf = [...predictions].sort((a, b) => b.qfProb - a.qfProb).slice(0, 8);
const sf = [...qf].sort((a, b) => (b.sfProb + 0.2 * b.qfProb) - (a.sfProb + 0.2 * a.qfProb)).slice(0, 4);
const finalists = [...sf].sort((a, b) => (b.finalProb + 0.15 * b.sfProb) - (a.finalProb + 0.15 * a.sfProb)).slice(0, 2);
const champion = [...finalists].sort((a, b) => (b.winProb + 0.1 * b.finalProb) - (a.winProb + 0.1 * a.finalProb))[0];
const qfSet = new Set(qf.map((p) => p.team));
const sfSet = new Set(sf.map((p) => p.team));
const finalSet = new Set(finalists.map((p) => p.team));

for (const p of predictions) {
  p.classification = p.team === champion.team ? "CHAMPION" :
    finalSet.has(p.team) ? "FINALIST" :
    sfSet.has(p.team) ? "SEMI-FINALIST" :
    qfSet.has(p.team) ? "QUARTER-FINALIST" :
    p.qfProb >= 0.18 ? "DARK HORSE" : "GROUP / R32 RISK";
}
predictions.sort((a, b) => b.powerScore - a.powerScore);

const wb = Workbook.create();
const dashboard = wb.worksheets.add("Sports Dashboard");
const predSheet = wb.worksheets.add("2026 Predictions");
const modelSheet = wb.worksheets.add("Model & Validation");
const histSheet = wb.worksheets.add("Historical Data");
const inputSheet = wb.worksheets.add("2026 Inputs");

const C = {
  navy: "#071426",
  navy2: "#0E223D",
  cyan: "#20D9FF",
  lime: "#B7F34A",
  magenta: "#FF4FA3",
  white: "#F7FAFC",
  text: "#D9E5F2",
  muted: "#91A6BC",
  line: "#29415D",
  surface: "#132C4B",
  pale: "#EAF2F8",
  green: "#26D07C",
  amber: "#FFCA4B",
  red: "#FF6B6B",
};

function titleBand(sheet, range, text, fill = C.navy) {
  const r = sheet.getRange(range);
  r.merge();
  r.values = [[text]];
  r.format = {
    fill,
    font: { bold: true, color: C.white, size: 20 },
    verticalAlignment: "center",
    horizontalAlignment: "left",
  };
}

function headerStyle(range, fill = C.navy2) {
  range.format = {
    fill,
    font: { bold: true, color: C.white },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: { preset: "all", style: "thin", color: C.line },
  };
}

function bodyStyle(range) {
  range.format = {
    fill: "#FFFFFF",
    font: { color: "#172B3A" },
    borders: { preset: "all", style: "thin", color: "#D7E1EA" },
    verticalAlignment: "center",
  };
}

// Dashboard
dashboard.showGridLines = false;
dashboard.getRange("A1:N36").format.fill = C.navy;
titleBand(dashboard, "A1:N2", "WORLD CUP 2026  |  SPORTS ANALYTICS");
dashboard.getRange("A3:N3").merge();
dashboard.getRange("A3").values = [["Historical signal. Tournament logic. One bold forecast."]];
dashboard.getRange("A3").format = { fill: C.navy, font: { italic: true, color: C.cyan, size: 11 } };
dashboard.getRange("A1:N36").format.rowHeight = 21;
dashboard.getRange("A1:N2").format.rowHeight = 32;

const cards = [
  ["A5:D5", "A6:D8", "TITLE PICK", champion.team, C.lime],
  ["E5:H5", "E6:H8", "RUNNER-UP CALL", finalists.find((p) => p.team !== champion.team).team, C.cyan],
  ["I5:K5", "I6:K8", "MODEL CONFIDENCE", `${Math.round(champion.winProb * 100)}% title probability`, C.magenta],
  ["L5:N5", "L6:N8", "FIELD SIZE", "48 teams", C.amber],
];
for (const [labelRange, valueRange, label, value, accent] of cards) {
  dashboard.getRange(labelRange).merge();
  dashboard.getRange(labelRange).values = [[label]];
  dashboard.getRange(labelRange).format = { fill: C.surface, font: { bold: true, color: accent, size: 10 }, horizontalAlignment: "center" };
  dashboard.getRange(valueRange).merge();
  dashboard.getRange(valueRange).values = [[value]];
  dashboard.getRange(valueRange).format = {
    fill: C.navy2,
    font: { bold: true, color: C.white, size: 16 },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    borders: { preset: "outside", style: "medium", color: accent },
    wrapText: true,
  };
}

dashboard.getRange("A10:H10").merge();
dashboard.getRange("A10").values = [["PROJECTED TOURNAMENT ELITE"]];
dashboard.getRange("A10:H10").format = { fill: C.surface, font: { bold: true, color: C.lime, size: 12 } };
dashboard.getRange("A11:H11").values = [["Seed", "Team", "Continent", "QF %", "SF %", "Final %", "Win %", "Call"]];
headerStyle(dashboard.getRange("A11:H11"));
const eliteRows = qf
  .sort((a, b) => b.powerScore - a.powerScore)
  .map((p, i) => [i + 1, p.team, p.continent, p.qfProb, p.sfProb, p.finalProb, p.winProb, p.classification]);
dashboard.getRange(`A12:H${11 + eliteRows.length}`).values = eliteRows;
bodyStyle(dashboard.getRange(`A12:H${11 + eliteRows.length}`));
dashboard.getRange(`D12:G${11 + eliteRows.length}`).format.numberFormat = "0.0%";
dashboard.getRange(`A12:A${11 + eliteRows.length}`).format.horizontalAlignment = "center";
dashboard.getRange(`H12:H${11 + eliteRows.length}`).format.font = { bold: true, color: C.navy2 };
dashboard.getRange(`D12:G${11 + eliteRows.length}`).conditionalFormats.add("dataBar", { color: C.cyan, gradient: true });

dashboard.getRange("A22:H22").merge();
dashboard.getRange("A22").values = [["MODEL READOUT"]];
dashboard.getRange("A22:H22").format = { fill: C.surface, font: { bold: true, color: C.cyan, size: 12 } };
const runner = finalists.find((p) => p.team !== champion.team);
const darkHorses = predictions.filter((p) => p.classification === "DARK HORSE").slice(0, 3).map((p) => p.team).join(", ");
dashboard.getRange("A23:H27").values = [
  ["Signal", "Analyst take", null, null, null, null, null, null],
  ["Winner prediction", `${champion.team} leads the title model with elite strength across FIFA rating, recent results and knockout pedigree.`, null, null, null, null, null, null],
  ["Final matchup", `${champion.team} vs ${runner.team}`, null, null, null, null, null, null],
  ["Semi-final field", sf.map((p) => p.team).join("  |  "), null, null, null, null, null, null],
  ["Dark-horse radar", darkHorses || "No team cleared the model's dark-horse threshold.", null, null, null, null, null, null],
];
for (let row = 23; row <= 27; row++) dashboard.getRange(`B${row}:H${row}`).merge();
dashboard.getRange("A23:H23").format = { fill: C.navy2, font: { bold: true, color: C.white }, borders: { preset: "all", style: "thin", color: C.line } };
dashboard.getRange("A24:H27").format = { fill: C.surface, font: { color: C.text }, borders: { preset: "all", style: "thin", color: C.line }, wrapText: true, verticalAlignment: "center" };
dashboard.getRange("A24:A27").format.font = { bold: true, color: C.lime };
dashboard.getRange("A24:H27").format.rowHeight = 34;

dashboard.getRange("A30:N33").merge();
dashboard.getRange("A30").values = [[
  "Method: regularized logistic ranking trained on 2002-2022 team-level data. Features cover recent form, scoring/defending rates, FIFA strength, squad value, age, host status and World Cup pedigree. Probabilities are field-calibrated; stage labels enforce an 8-4-2-1 tournament funnel."
]];
dashboard.getRange("A30").format = { fill: C.navy2, font: { color: C.muted, italic: true, size: 10 }, wrapText: true, verticalAlignment: "center", borders: { preset: "outside", style: "thin", color: C.line } };
dashboard.getRange("A30:N33").format.rowHeight = 25;

dashboard.getRange("P1:R9").values = [
  ["Team", "Quarter-final %", "Title %"],
  ...predictions.slice(0, 8).map((p) => [p.team, p.qfProb, p.winProb]),
];
const contenderChart = dashboard.charts.add("bar", dashboard.getRange("P1:R9"));
contenderChart.title = "Top Contenders: Advancement vs Title Odds";
contenderChart.hasLegend = true;
contenderChart.xAxis = { axisType: "textAxis" };
contenderChart.yAxis = { numberFormatCode: "0%" };
contenderChart.setPosition("J10", "N27");

// Predictions sheet
predSheet.showGridLines = false;
titleBand(predSheet, "A1:K2", "2026 TEAM PERFORMANCE PREDICTIONS");
predSheet.getRange("A3:K3").merge();
predSheet.getRange("A3").values = [["Sort, filter and scout the full 48-team field. Stage probabilities are calibrated to tournament slots."]];
predSheet.getRange("A3").format = { fill: C.pale, font: { italic: true, color: C.navy2 } };
const predHeaders = ["Power Rank", "Team", "Continent", "FIFA Rank", "Squad Value (€m)", "QF Probability", "SF Probability", "Final Probability", "Title Probability", "Performance Call", "Model Score"];
predSheet.getRange("A5:K5").values = [predHeaders];
headerStyle(predSheet.getRange("A5:K5"));
const predRows = predictions.map((p, i) => [
  i + 1, p.team, p.continent, p.fifaRank, p.marketValue / 1e6, p.qfProb, p.sfProb, p.finalProb, p.winProb, p.classification, p.powerScore,
]);
predSheet.getRange(`A6:K${5 + predRows.length}`).values = predRows;
bodyStyle(predSheet.getRange(`A6:K${5 + predRows.length}`));
predSheet.getRange(`E6:E${5 + predRows.length}`).format.numberFormat = "€0.0";
predSheet.getRange(`F6:I${5 + predRows.length}`).format.numberFormat = "0.0%";
predSheet.getRange(`K6:K${5 + predRows.length}`).format.numberFormat = "0.0";
predSheet.getRange(`F6:I${5 + predRows.length}`).conditionalFormats.add("colorScale", { colors: [C.pale, C.cyan, C.lime], thresholds: ["min", "50%", "max"] });
predSheet.getRange(`J6:J${5 + predRows.length}`).conditionalFormats.add("containsText", { text: "CHAMPION", format: { fill: C.lime, font: { bold: true, color: C.navy } } });
predSheet.getRange(`J6:J${5 + predRows.length}`).conditionalFormats.add("containsText", { text: "SEMI", format: { fill: "#C9F3FF", font: { bold: true, color: C.navy } } });
predSheet.getRange(`J6:J${5 + predRows.length}`).conditionalFormats.add("containsText", { text: "QUARTER", format: { fill: "#E5F8C8", font: { bold: true, color: C.navy } } });
predSheet.tables.add(`A5:K${5 + predRows.length}`, true, "Predictions2026");
predSheet.freezePanes.freezeRows(5);

// Model sheet
modelSheet.showGridLines = false;
titleBand(modelSheet, "A1:H2", "MODEL VALIDATION & SIGNALS");
modelSheet.getRange("A4:E4").values = [["Target", "Tournament Slots", "Selected L2", "Edition CV Precision@K", "Edition CV AUC"]];
headerStyle(modelSheet.getRange("A4:E4"));
const valRows = targets.map((t) => [
  t.replaceAll("_", " ").toUpperCase(),
  stageCounts[t],
  validation[t].lambda,
  validation[t].meanPrecision,
  validation[t].auc,
]);
modelSheet.getRange("A5:E8").values = valRows;
bodyStyle(modelSheet.getRange("A5:E8"));
modelSheet.getRange("D5:E8").format.numberFormat = "0.0%";
modelSheet.getRange("A11:H11").merge();
modelSheet.getRange("A11").values = [["HOW TO READ THE MODEL"]];
modelSheet.getRange("A11:H11").format = { fill: C.navy2, font: { bold: true, color: C.cyan } };
modelSheet.getRange("A12:H17").merge();
modelSheet.getRange("A12").values = [[
  "Validation leaves out one complete World Cup edition at a time, trains on the other five, and checks whether the model ranks the real qualifiers inside the correct top-K cutoff. Precision@K is the share of actual teams captured in the projected slots. AUC measures overall ranking separation. The 2026 classifications are nested and constrained to 8 quarter-finalists, 4 semi-finalists, 2 finalists and 1 champion."
]];
modelSheet.getRange("A12").format = { fill: C.pale, font: { color: C.navy2 }, wrapText: true, verticalAlignment: "top", borders: { preset: "outside", style: "thin", color: "#C8D6E3" } };
modelSheet.getRange("A12:H17").format.rowHeight = 25;
modelSheet.getRange("G4:H8").values = [
  ["Target", "Precision@K"],
  ...targets.map((t) => [t.replaceAll("_", " "), validation[t].meanPrecision]),
];
const validationChart = modelSheet.charts.add("bar", modelSheet.getRange("G4:H8"));
validationChart.title = "Cross-Edition Hit Rate";
validationChart.hasLegend = false;
validationChart.yAxis = { numberFormatCode: "0%" };
validationChart.setPosition("J3", "P17");

// Raw data tabs
const rawHeaders = Object.keys(trainRaw[0]);
histSheet.getRangeByIndexes(0, 0, 1, rawHeaders.length).values = [rawHeaders];
histSheet.getRangeByIndexes(1, 0, trainRaw.length, rawHeaders.length).values = trainRaw.map((r) => rawHeaders.map((h) => {
  const value = r[h];
  return value === "" ? null : (Number.isNaN(Number(value)) ? value : Number(value));
}));
headerStyle(histSheet.getRangeByIndexes(0, 0, 1, rawHeaders.length));
bodyStyle(histSheet.getRangeByIndexes(1, 0, trainRaw.length, rawHeaders.length));
histSheet.tables.add(`A1:X${trainRaw.length + 1}`, true, "HistoricalWorldCups");
histSheet.freezePanes.freezeRows(1);

inputSheet.getRangeByIndexes(0, 0, 1, rawHeaders.length).values = [rawHeaders];
inputSheet.getRangeByIndexes(1, 0, testRaw.length, rawHeaders.length).values = testRaw.map((r) => rawHeaders.map((h) => {
  const value = r[h];
  return value === "" ? null : (Number.isNaN(Number(value)) ? value : Number(value));
}));
headerStyle(inputSheet.getRangeByIndexes(0, 0, 1, rawHeaders.length));
bodyStyle(inputSheet.getRangeByIndexes(1, 0, testRaw.length, rawHeaders.length));
inputSheet.tables.add(`A1:X${testRaw.length + 1}`, true, "WorldCup2026Inputs");
inputSheet.freezePanes.freezeRows(1);

// Widths and layout
for (const sheet of [dashboard, predSheet, modelSheet, histSheet, inputSheet]) {
  sheet.getUsedRange().format.font = { name: "Aptos", size: 10 };
}
dashboard.getRange("A:A").format.columnWidth = 12;
dashboard.getRange("B:B").format.columnWidth = 18;
dashboard.getRange("C:C").format.columnWidth = 16;
dashboard.getRange("D:G").format.columnWidth = 11;
dashboard.getRange("H:H").format.columnWidth = 19;
dashboard.getRange("I:N").format.columnWidth = 12;
dashboard.getRange("P:R").format.columnWidth = 12;
dashboard.getRange("P:R").format.font = { color: C.navy };
predSheet.getRange("A:A").format.columnWidth = 11;
predSheet.getRange("B:B").format.columnWidth = 19;
predSheet.getRange("C:C").format.columnWidth = 17;
predSheet.getRange("D:I").format.columnWidth = 14;
predSheet.getRange("J:J").format.columnWidth = 20;
predSheet.getRange("K:K").format.columnWidth = 13;
modelSheet.getRange("A:A").format.columnWidth = 24;
modelSheet.getRange("B:E").format.columnWidth = 19;
modelSheet.getRange("F:P").format.columnWidth = 12;
histSheet.getUsedRange().format.autofitColumns();
inputSheet.getUsedRange().format.autofitColumns();
histSheet.getRange("A:X").format.columnWidth = 16;
histSheet.getRange("B:B").format.columnWidth = 22;
inputSheet.getRange("A:X").format.columnWidth = 16;
inputSheet.getRange("B:B").format.columnWidth = 22;

await fs.mkdir(outputDir, { recursive: true });

const dashboardPreview = await wb.render({ sheetName: "Sports Dashboard", range: "A1:N33", scale: 1.25, format: "png" });
await fs.writeFile(path.join(outputDir, "dashboard_preview.png"), new Uint8Array(await dashboardPreview.arrayBuffer()));
const predictionsPreview = await wb.render({ sheetName: "2026 Predictions", range: "A1:K28", scale: 1, format: "png" });
await fs.writeFile(path.join(outputDir, "predictions_preview.png"), new Uint8Array(await predictionsPreview.arrayBuffer()));
const modelPreview = await wb.render({ sheetName: "Model & Validation", range: "A1:P17", scale: 1, format: "png" });
await fs.writeFile(path.join(outputDir, "model_preview.png"), new Uint8Array(await modelPreview.arrayBuffer()));

const keyCheck = await wb.inspect({
  kind: "table",
  range: "Sports Dashboard!A1:N33",
  include: "values,formulas",
  tableMaxRows: 33,
  tableMaxCols: 14,
  maxChars: 9000,
});
console.log(keyCheck.ndjson);
const errorCheck = await wb.inspect({
  kind: "match",
  searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
  options: { useRegex: true, maxResults: 100 },
  summary: "final formula error scan",
});
console.log(errorCheck.ndjson);

const xlsx = await SpreadsheetFile.exportXlsx(wb);
await xlsx.save(outputPath);

console.log(JSON.stringify({
  outputPath,
  champion: champion.team,
  runnerUp: runner.team,
  semifinalists: sf.map((p) => p.team),
  quarterfinalists: qf.map((p) => p.team),
  darkHorses: predictions.filter((p) => p.classification === "DARK HORSE").slice(0, 5).map((p) => p.team),
  validation,
}, null, 2));
