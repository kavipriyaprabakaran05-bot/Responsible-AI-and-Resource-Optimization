/**
 * Optimizer Module
 * Provides suggestions based on dataset analysis and model metrics.
 */

export function getOptimizationSuggestions(biasData, modelData) {
    const suggestions = [];

    // Bias-related suggestions
    if (biasData && biasData.warnings.length > 0) {
        const severe = biasData.warnings.find(w => w.severity === 'high');
        if (severe) {
            suggestions.push(`🚨 CRITICAL: High imbalance in "${severe.column}". Consider undersampling "${severe.value}" to prevent model bias.`);
        } else {
            suggestions.push("⚠️ Recommendation: Use oversampling/SMOTE on minority classes for a fairer model.");
        }
    } else {
        suggestions.push("✅ Ethics: Dataset is balanced. Ready for production-grade fairness testing.");
    }

    // Fairness specific
    if (biasData && biasData.fairnessScore < 70) {
        suggestions.push(`📉 Low Fairness Score: ${biasData.fairnessScore}/100. Diversify your data collection strategy.`);
    }

    // Model-related suggestions
    if (modelData) {
        const time = parseFloat(modelData.trainTime);
        if (time > 100) {
            suggestions.push("🚀 Efficiency: Reduce features to speed up training on mobile/edge devices.");
        }

        if (biasData && biasData.totalRows > 1000) {
            suggestions.push("📉 Performance: Use batch training to scale with larger datasets.");
        }

        if (modelData.modelType === 'neural' && time > 500) {
            suggestions.push("💡 Optimization: Small Neural Nets are resource-heavy; use Logistic Regression if accuracy is similar.");
        }
    }

    // General best practices
    suggestions.push("💡 Feature Engineering: Remove unique IDs before training to improve generalization.");
    suggestions.push("🔒 Privacy: Normalize numerical columns for stable and faster model convergence.");

    return suggestions;
}
