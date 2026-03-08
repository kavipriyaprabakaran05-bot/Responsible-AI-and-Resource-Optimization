/**
 * Model Trainer Module
 * Enhanced with Model Comparison (Logistic vs Neural Network).
 */

export async function trainSimpleModel(data, type = 'logistic') {
    if (!data || data.length < 5) {
        throw new Error("Insufficient data for training. Need at least 5 rows.");
    }

    const start = performance.now();

    // Prepare data
    const keys = Object.keys(data[0]);
    const numKeys = keys.filter(k => typeof data[0][k] === 'number');

    if (numKeys.length < 2) {
        throw new Error("Dataset requires at least two numeric columns (features and label).");
    }

    const featureCol = numKeys[0];
    const labelCol = numKeys[numKeys.length - 1];

    const xs = data.map(d => d[featureCol]);
    const ys = data.map(d => d[labelCol]);

    const tensorXs = tf.tensor2d(xs, [xs.length, 1]);
    const tensorYs = tf.tensor2d(ys, [ys.length, 1]);

    let model;
    if (type === 'logistic') {
        // Simple Linear/Logistic Regression
        model = tf.sequential();
        model.add(tf.layers.dense({ units: 1, inputShape: [1] }));
    } else {
        // Small Neural Network
        model = tf.sequential();
        model.add(tf.layers.dense({ units: 8, activation: 'relu', inputShape: [1] }));
        model.add(tf.layers.dense({ units: 4, activation: 'relu' }));
        model.add(tf.layers.dense({ units: 1 }));
    }

    model.compile({
        loss: 'meanSquaredError',
        optimizer: 'sgd'
    });

    // Train the model
    const history = await model.fit(tensorXs, tensorYs, {
        epochs: type === 'logistic' ? 30 : 50,
        verbose: 0
    });

    const end = performance.now();

    // Estimate Model Size
    const weights = model.getWeights();
    let weightCount = 0;
    weights.forEach(w => weightCount += w.size);
    const sizeEstimate = weightCount * 4; // 4 bytes per float32

    return {
        accuracy: (100 - history.history.loss[history.history.loss.length - 1] * 100).toFixed(2),
        trainTime: (end - start).toFixed(2) + ' ms',
        modelSize: sizeEstimate + ' bytes',
        featureUsed: featureCol,
        labelUsed: labelCol,
        paramCount: weightCount,
        modelType: type,
        rawModel: model
    };
}
