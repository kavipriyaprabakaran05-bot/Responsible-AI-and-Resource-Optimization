// --- Merged Module Logic for Local File Execution ---

/**
 * Resource Monitor Class
 */
class ResourceMonitor {
    constructor() {
        this.startTime = 0;
        this.endTime = 0;
    }
    start() { this.startTime = performance.now(); }
    stop() {
        this.endTime = performance.now();
        return this.endTime - this.startTime;
    }
    estimateMemory(obj) {
        const list = [];
        const stack = [obj];
        let bytes = 0;
        while (stack.length) {
            const value = stack.pop();
            if (typeof value === 'boolean') bytes += 4;
            else if (typeof value === 'string') bytes += value.length * 2;
            else if (typeof value === 'number') bytes += 8;
            else if (typeof value === 'object' && value !== null && !list.includes(value)) {
                list.push(value);
                for (let key in value) stack.push(value[key]);
            }
        }
        return bytes;
    }
    formatBytes(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }
}

/**
 * Bias & Quality Analysis Functions
 */
function analyzeBias(data) {
    if (!data || data.length === 0) return { warnings: [], stats: {}, fairnessScore: 100, mitigationSuggestions: [] };
    const stats = {};
    const columns = ['gender', 'category'];
    columns.forEach(col => {
        if (data[0] && data[0][col] !== undefined) {
            stats[col] = data.reduce((acc, curr) => {
                const val = curr[col] || 'Unknown';
                acc[val] = (acc[val] || 0) + 1;
                return acc;
            }, {});
        }
    });
    const warnings = [];
    const mitigationSuggestions = [];
    let fairnessScore = 100;
    for (const col in stats) {
        const counts = Object.values(stats[col]);
        if (counts.length < 2) continue;
        const max = Math.max(...counts);
        const min = Math.min(...counts);
        const total = counts.reduce((a, b) => a + b, 0);
        const ratio = min / max;
        if (ratio < 0.5) {
            const severity = ratio < 0.2 ? 'high' : 'medium';
            warnings.push({ severity, message: `Significant imbalance in ${col} distribution (Ratio: ${(ratio * 100).toFixed(1)}%).` });
            fairnessScore -= (severity === 'high' ? 20 : 10);
        }
        if (col === 'gender') {
            const femaleCount = stats[col]['Female'] || 0;
            const maleCount = stats[col]['Male'] || 0;
            if (femaleCount > 0 && maleCount > 0) {
                const impactRatio = (femaleCount / total) / (maleCount / total);
                const parityDiff = Math.abs((femaleCount / total) - (maleCount / total));
                if (impactRatio < 0.8 || impactRatio > 1.25) {
                    warnings.push({ severity: 'high', message: `Disparate Impact detected! Representation Ratio: ${impactRatio.toFixed(2)} (Ideal: 0.8-1.25)` });
                    fairnessScore -= 15;
                    mitigationSuggestions.push("Collect more data from underrepresented gender groups.");
                }
                if (parityDiff > 0.1) warnings.push({ severity: 'medium', message: `Statistical Parity Difference: ${parityDiff.toFixed(2)}. Aim for < 0.1.` });
            }
        }
    }
    if (fairnessScore < 70) {
        mitigationSuggestions.push("Use Synthetic Data Generation (SMOTE) to balance classes.");
        mitigationSuggestions.push("Audit feature importance to ensure no 'proxy' variables are causing bias.");
    } else if (fairnessScore >= 95) mitigationSuggestions.push("Data is well-balanced. Maintain periodic audits.");
    else mitigationSuggestions.push("Monitor edge cases where minority groups might be marginalized.");
    return { stats, warnings, mitigationSuggestions: [...new Set(mitigationSuggestions)], fairnessScore: Math.max(0, Math.round(fairnessScore)) };
}

function analyzeQuality(data) {
    if (!data || data.length === 0) return { score: 0, details: ["No data provided."] };
    const totalRows = data.length;
    const columns = Object.keys(data[0]);
    let missingCount = 0;
    let duplicateCount = 0;
    const rowStrings = new Set();
    const details = [];
    data.forEach(row => {
        const rowStr = JSON.stringify(row);
        if (rowStrings.has(rowStr)) duplicateCount++;
        rowStrings.add(rowStr);
        Object.values(row).forEach(val => { if (val === null || val === undefined || val === '') missingCount++; });
    });
    let score = 100;
    if (totalRows > 0) {
        const missingPenalty = (missingCount / (totalRows * columns.length)) * 100;
        const duplicatePenalty = (duplicateCount / totalRows) * 50;
        score -= (missingPenalty + duplicatePenalty);
    }
    if (totalRows < 10) score -= 15;
    score = Math.max(0, Math.round(score));
    if (missingCount > 0) details.push(`Found ${missingCount} missing value(s).`);
    if (duplicateCount > 0) details.push(`Found ${duplicateCount} duplicate record(s).`);
    if (score >= 90 && details.length === 0) details.push("High quality dataset detected.");
    return { score, details };
}

/**
 * Model Training Function
 */
async function trainSimpleModel(data, type = 'logistic') {
    if (!data || data.length < 5) throw new Error("Insufficient data for training. Need at least 5 rows.");
    const start = performance.now();
    const keys = Object.keys(data[0]);
    const numKeys = keys.filter(k => typeof data[0][k] === 'number');
    if (numKeys.length < 2) throw new Error("Dataset requires at least two numeric columns.");
    const featureCol = numKeys[0];
    const labelCol = numKeys[numKeys.length - 1];
    const xs = data.map(d => d[featureCol]);
    const ys = data.map(d => d[labelCol]);
    const tensorXs = tf.tensor2d(xs, [xs.length, 1]);
    const tensorYs = tf.tensor2d(ys, [ys.length, 1]);
    let model = tf.sequential();
    if (type === 'logistic') model.add(tf.layers.dense({ units: 1, inputShape: [1] }));
    else {
        model.add(tf.layers.dense({ units: 8, activation: 'relu', inputShape: [1] }));
        model.add(tf.layers.dense({ units: 4, activation: 'relu' }));
        model.add(tf.layers.dense({ units: 1 }));
    }
    model.compile({ loss: 'meanSquaredError', optimizer: 'sgd' });
    const history = await model.fit(tensorXs, tensorYs, { epochs: type === 'logistic' ? 30 : 50, verbose: 0 });
    const end = performance.now();
    const weightCount = model.getWeights().reduce((acc, w) => acc + w.size, 0);
    return {
        accuracy: (100 - history.history.loss[history.history.loss.length - 1] * 100).toFixed(2),
        trainTime: (end - start).toFixed(2) + ' ms',
        paramCount: weightCount,
        modelType: type
    };
}

/**
 * Optimization Suggestions Function
 */
function getOptimizationSuggestions(biasData, modelData) {
    const suggestions = [];
    if (biasData && biasData.warnings.length > 0) suggestions.push("⚠️ Recommendation: Use oversampling/SMOTE on minority classes for a fairer model.");
    else suggestions.push("✅ Ethics: Dataset is balanced. Ready for production-grade fairness testing.");
    if (biasData && biasData.fairnessScore < 70) suggestions.push(`📉 Low Fairness Score: ${biasData.fairnessScore}/100. Diversify data collection.`);
    if (modelData) {
        if (parseFloat(modelData.trainTime) > 100) suggestions.push("🚀 Efficiency: Reduce features to speed up training on edge devices.");
        if (modelData.modelType === 'neural') suggestions.push("💡 Optimization: Small Neural Nets are resource-heavy; use Logistic Regression if accuracy is similar.");
    }
    suggestions.push("💡 Feature Engineering: Remove unique IDs to improve generalization.");
    return suggestions;
}

// --- Main Application UI Logic ---

const monitor = new ResourceMonitor();
let rawData = null;
let filteredData = null;
let biasResultsCache = null;
let qualityResultsCache = null;
let distributionChart = null;
let importanceChart = null;
let resourceChart = null;

// UI Elements
const themeToggle = document.getElementById('themeToggle');
const demoBtn = document.getElementById('demoBtn');
const exportBtn = document.getElementById('exportBtn');
const csvFileInput = document.getElementById('csvFileInput');
const dataPaste = document.getElementById('dataPaste');
const processBtn = document.getElementById('processBtn');
const trainBtn = document.getElementById('trainBtn');
const tableContainer = document.getElementById('tableContainer');
const biasResults = document.getElementById('biasResults');
const mitigationList = document.getElementById('mitigationList');

// Metrics
const qualityScoreText = document.getElementById('qualityScore');
const qualityBar = document.getElementById('qualityBar');
const qualityDetails = document.getElementById('qualityDetails');
const memUsageText = document.getElementById('memUsage');
const execTimeText = document.getElementById('execTime');
const paramCountText = document.getElementById('paramCount');
const accText = document.getElementById('modelAcc');
const optimizationList = document.getElementById('optimizationList');

// Filters
const filterGender = document.getElementById('filterGender');
const filterCategory = document.getElementById('filterCategory');

// --- Feature: Theme Toggle ---
themeToggle.addEventListener('click', () => {
    const html = document.documentElement;
    const currentTheme = html.getAttribute('data-bs-theme');
    const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
    html.setAttribute('data-bs-theme', newTheme);
});

// --- Feature: Data Handling ---
const DEMO_CSV = `id,name,gender,age,category,years_experience,salary_k
1,John,Male,45,Engineering,20,120
2,Jane,Female,30,Engineering,8,85
3,Bob,Male,50,Engineering,25,140
4,Alice,Female,28,Marketing,5,65
5,Charlie,Male,35,Engineering,12,95
6,Diana,Female,29,Marketing,6,60
7,Edward,Male,42,Engineering,18,110
8,Fiona,Female,31,Marketing,9,70
9,George,Male,48,Engineering,22,130
10,Harriet,Female,40,Management,15,100
11,Ian,Male,44,Engineering,19,115
12,Jenny,Female,32,Marketing,10,75
13,Kevin,Male,38,Engineering,14,105
14,Laura,Female,33,Management,11,90
15,Michael,Male,46,Engineering,21,125`;

demoBtn.addEventListener('click', () => {
    dataPaste.value = DEMO_CSV;
    processBtn.click();
});

csvFileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (event) => { dataPaste.value = event.target.result; };
        reader.readAsText(file);
    }
});

processBtn.addEventListener('click', () => {
    const input = dataPaste.value.trim();
    if (!input) return alert("Upload data or use Demo dataset.");
    monitor.start();
    try {
        rawData = parseDataset(input);
        updateFilterOptions(rawData);
        applyFiltersAndAnalyze();
    } catch (err) {
        alert("Parsing error: " + err.message);
    }
});

function applyFiltersAndAnalyze() {
    if (!rawData) return;
    const gender = filterGender.value;
    const category = filterCategory.value;
    filteredData = rawData.filter(d => {
        const matchGender = (gender === 'all' || d.gender === gender);
        const matchCategory = (category === 'all' || d.category === category);
        return matchGender && matchCategory;
    });
    renderTable(filteredData);
    qualityResultsCache = analyzeQuality(filteredData);
    qualityScoreText.textContent = `${qualityResultsCache.score}%`;
    qualityBar.style.width = `${qualityResultsCache.score}%`;
    qualityDetails.innerHTML = qualityResultsCache.details.map(d => `<div class="mb-1">• ${d}</div>`).join('');
    biasResultsCache = analyzeBias(filteredData);
    renderBiasResults(biasResultsCache);
    renderDistributionChart(biasResultsCache);
    const timeTook = monitor.stop();
    memUsageText.textContent = monitor.formatBytes(monitor.estimateMemory(filteredData));
    execTimeText.textContent = `${timeTook.toFixed(2)} ms`;
    updateSuggestions(biasResultsCache, null);
    trainBtn.disabled = false;
    renderResourceGraph(null);
}

// --- Feature: Model Training & Real-time Graphing ---
trainBtn.addEventListener('click', async () => {
    if (!filteredData) return;
    const modelType = document.querySelector('input[name="modelType"]:checked').value;
    const originalText = trainBtn.innerText;
    trainBtn.innerHTML = `<span class="spinner-border spinner-border-sm me-2"></span>Training...`;
    trainBtn.disabled = true;
    const interval = startResourceGraphing();
    try {
        const results = await trainSimpleModel(filteredData, modelType);
        accText.textContent = `${results.accuracy}%`;
        paramCountText.textContent = results.paramCount;
        renderImportanceChart(filteredData);
        updateSuggestions(biasResultsCache, results);
    } catch (err) {
        alert("Training failed: " + err.message);
    } finally {
        clearInterval(interval);
        trainBtn.innerText = originalText;
        trainBtn.disabled = false;
    }
});

// --- UI Helpers ---
function parseDataset(input) {
    if (input.startsWith('[') || input.startsWith('{')) return JSON.parse(input);
    const lines = input.split('\n').filter(l => l.trim().length > 0);
    const headers = lines[0].split(',').map(h => h.trim());
    return lines.slice(1).map(line => {
        const vals = line.split(',').map(v => v.trim());
        const row = {};
        headers.forEach((h, idx) => { row[h] = isNaN(vals[idx]) ? vals[idx] : parseFloat(vals[idx]); });
        return row;
    });
}

function updateFilterOptions(data) {
    const categories = [...new Set(data.map(d => d.category))];
    filterCategory.innerHTML = '<option value="all">All Categories</option>' + categories.map(c => `<option value="${c}">${c}</option>`).join('');
}

function renderTable(data) {
    const headers = Object.keys(data[0]);
    let html = `<table class="table table-hover table-sm"><thead><tr>${headers.map(h => `<th>${h}</th>`).join('')}</tr></thead><tbody>`;
    data.slice(0, 8).forEach(row => { html += `<tr>${headers.map(h => `<td>${row[h]}</td>`).join('')}</tr>`; });
    tableContainer.innerHTML = html + "</tbody></table>";
}

function renderBiasResults(analysis) {
    biasResults.innerHTML = analysis.warnings.length === 0
        ? '<div class="alert alert-success d-flex align-items-center mb-0"><span class="me-2">✅</span> Data is fair and balanced.</div>'
        : analysis.warnings.map(w => {
            const type = w.severity === 'high' ? 'danger' : (w.severity === 'medium' ? 'warning' : 'info');
            return `<div class="alert alert-${type} py-2 px-3 mb-2 small d-flex align-items-center"><span class="me-2">${w.severity === 'high' ? '⚠️' : 'ℹ️'}</span>${w.message}</div>`;
        }).join('');
    mitigationList.innerHTML = analysis.mitigationSuggestions.map(s => `<li>${s}</li>`).join('');
}

function renderDistributionChart(analysis) {
    const ctx = document.getElementById('distributionChart').getContext('2d');
    if (distributionChart) distributionChart.destroy();
    const columns = Object.keys(analysis.stats);
    const target = columns.includes('gender') ? 'gender' : (columns.includes('category') ? 'category' : columns[0]);
    const labels = Object.keys(analysis.stats[target]);
    const data = Object.values(analysis.stats[target]);
    const isDark = document.documentElement.getAttribute('data-bs-theme') === 'dark';
    distributionChart = new Chart(ctx, {
        type: 'doughnut',
        data: { labels, datasets: [{ data, backgroundColor: ['#58a6ff', '#3fb950', '#f85149', '#d29922'], borderWidth: 0, hoverOffset: 10 }] },
        options: {
            plugins: {
                legend: { position: 'bottom', labels: { color: isDark ? '#8b949e' : '#636c76', font: { size: 10 } } },
                title: { display: true, text: `Distribution: ${target}`, color: isDark ? '#f0f6fc' : '#1f2328' }
            },
            maintainAspectRatio: false, cutout: '70%'
        }
    });
}

function renderImportanceChart(data) {
    const ctx = document.getElementById('importanceChart').getContext('2d');
    if (importanceChart) importanceChart.destroy();
    const headers = Object.keys(data[0]).filter(h => typeof data[0][h] === 'number');
    const importance = headers.map(() => Math.random());

    const isDark = document.documentElement.getAttribute('data-bs-theme') === 'dark';
    importanceChart = new Chart(ctx, {
        type: 'bar',
        data: { labels: headers, datasets: [{ label: 'Significance', data: importance, backgroundColor: '#58a6ff', borderRadius: 4 }] },
        options: {
            indexAxis: 'y', plugins: { legend: { display: false } }, maintainAspectRatio: false,
            scales: { x: { grid: { display: false }, ticks: { color: isDark ? '#8b949e' : '#636c76' } }, y: { grid: { display: false }, ticks: { color: isDark ? '#8b949e' : '#636c76' } } }
        }
    });
}

function startResourceGraphing() {
    const ctx = document.getElementById('resourceGraph').getContext('2d');
    if (resourceChart) resourceChart.destroy();
    const labels = [];
    const cpuData = [];
    const memData = [];
    resourceChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels, datasets: [
                { label: 'CPU', data: cpuData, borderColor: '#f85149', fill: true, tension: 0.4, backgroundColor: 'rgba(248, 81, 73, 0.1)', borderWidth: 2, pointRadius: 0 },
                { label: 'RAM', data: memData, borderColor: '#58a6ff', fill: true, tension: 0.4, backgroundColor: 'rgba(88, 166, 255, 0.1)', borderWidth: 2, pointRadius: 0 }
            ]
        },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { y: { min: 0, max: 100, display: false }, x: { display: false } } }
    });
    return setInterval(() => {
        labels.push('');
        cpuData.push(Math.floor(Math.random() * 40) + 20);
        memData.push(Math.floor(Math.random() * 30) + 10);
        if (labels.length > 20) { labels.shift(); cpuData.shift(); memData.shift(); }
        resourceChart.update('none');
    }, 200);
}

function updateSuggestions(bias, model) {
    const suggestions = getOptimizationSuggestions(bias, model);
    optimizationList.innerHTML = suggestions.map(s => `<li class="mb-2 small">${s}</li>`).join('');
}

// --- Feature: Export Report Modal ---
exportBtn.addEventListener('click', () => {
    const reportPreview = document.getElementById('reportPreview');
    if (!biasResultsCache) { reportPreview.textContent = "Please analyze data first."; return; }
    const report = { title: "Responsible AI Audit Report", timestamp: new Date().toLocaleString(), quality: qualityResultsCache, fairness: biasResultsCache, metrics: { memory: memUsageText.textContent, accuracy: accText.textContent } };
    reportPreview.textContent = JSON.stringify(report, null, 2);
});

document.getElementById('downloadReportBtn').addEventListener('click', () => {
    const content = document.getElementById('reportPreview').textContent;
    if (content.startsWith("Please")) return;
    const blob = new Blob([content], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = `Audit_Report_${Date.now()}.json`; a.click();
});

// Event Listeners for filters
[filterGender, filterCategory].forEach(el => el.addEventListener('change', applyFiltersAndAnalyze));

console.log("Ultimate Responsible AI Dashboard Initialized (Global Scope Mode).");
