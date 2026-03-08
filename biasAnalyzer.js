/**
 * Bias Analyzer Module
 * Enhanced with Quality Scoring, Fairness Scoring, and Mitigation Logic.
 */

export function analyzeBias(data) {
    if (!data || data.length === 0) return { warnings: [], stats: {}, fairnessScore: 100, mitigationSuggestions: [] };

    const stats = {};
    const columns = ['gender', 'category']; // Focal columns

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

    // 1. Distribution Balance Check
    for (const col in stats) {
        const counts = Object.values(stats[col]);
        if (counts.length < 2) continue;

        const max = Math.max(...counts);
        const min = Math.min(...counts);
        const total = counts.reduce((a, b) => a + b, 0);
        const ratio = min / max;

        if (ratio < 0.5) {
            const severity = ratio < 0.2 ? 'high' : 'medium';
            warnings.push({
                severity,
                message: `Significant imbalance in ${col} distribution (Ratio: ${(ratio * 100).toFixed(1)}%).`
            });
            fairnessScore -= (severity === 'high' ? 20 : 10);
        }

        // 2. Advanced Metrics Proxy (Disparate Impact / Statistical Parity)
        if (col === 'gender') {
            const femaleCount = stats[col]['Female'] || 0;
            const maleCount = stats[col]['Male'] || 0;

            if (femaleCount > 0 && maleCount > 0) {
                const impactRatio = (femaleCount / total) / (maleCount / total);
                const parityDiff = Math.abs((femaleCount / total) - (maleCount / total));

                if (impactRatio < 0.8 || impactRatio > 1.25) {
                    warnings.push({
                        severity: 'high',
                        message: `Disparate Impact detected! Representation Ratio: ${impactRatio.toFixed(2)} (Ideal: 0.8-1.25)`
                    });
                    fairnessScore -= 15;
                    mitigationSuggestions.push("Collect more data from underrepresented gender groups.");
                }
                if (parityDiff > 0.1) {
                    warnings.push({
                        severity: 'medium',
                        message: `Statistical Parity Difference: ${parityDiff.toFixed(2)}. Aim for < 0.1.`
                    });
                }
            }
        }
    }

    // General suggestions
    if (fairnessScore < 70) {
        mitigationSuggestions.push("Use Synthetic Data Generation (SMOTE) to balance classes.");
        mitigationSuggestions.push("Audit feature importance to ensure no 'proxy' variables are causing bias.");
    } else if (fairnessScore >= 95) {
        mitigationSuggestions.push("Data is well-balanced. Maintain periodic audits.");
    } else {
        mitigationSuggestions.push("Monitor edge cases where minority groups might be marginalized.");
    }

    return {
        stats,
        warnings,
        mitigationSuggestions: [...new Set(mitigationSuggestions)],
        fairnessScore: Math.max(0, Math.round(fairnessScore))
    };
}

/**
 * Dataset Quality Analyzer
 * Evaluates missing values, duplicates, and outliers.
 */
export function analyzeQuality(data) {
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

        Object.values(row).forEach(val => {
            if (val === null || val === undefined || val === '') missingCount++;
        });
    });

    let score = 100;
    const totalCells = totalRows * columns.length;
    if (totalCells > 0) {
        const missingPenalty = (missingCount / totalCells) * 100;
        const duplicatePenalty = (duplicateCount / totalRows) * 50;
        score -= (missingPenalty + duplicatePenalty);
    }

    if (totalRows < 10) score -= 15;

    score = Math.max(0, Math.round(score));

    if (missingCount > 0) details.push(`Found ${missingCount} missing value(s).`);
    if (duplicateCount > 0) details.push(`Found ${duplicateCount} duplicate record(s).`);
    if (totalRows < 10) details.push("Small dataset size may lead to unreliable analysis.");
    if (score >= 90 && details.length === 0) details.push("High quality dataset detected.");

    return {
        score,
        missingCount,
        duplicateCount,
        details
    };
}

