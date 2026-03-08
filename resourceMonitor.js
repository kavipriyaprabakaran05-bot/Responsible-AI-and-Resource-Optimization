/**
 * Resource Monitor Module
 * Estimates execution time and memory usage.
 */

export class ResourceMonitor {
    constructor() {
        this.startTime = 0;
        this.endTime = 0;
    }

    start() {
        this.startTime = performance.now();
    }

    stop() {
        this.endTime = performance.now();
        return this.endTime - this.startTime;
    }

    /**
     * Estimates memory usage of a JavaScript object in bytes.
     * Note: This is a rough approximation.
     */
    estimateMemory(obj) {
        const list = [];
        const stack = [obj];
        let bytes = 0;

        while (stack.length) {
            const value = stack.pop();

            if (typeof value === 'boolean') {
                bytes += 4;
            } else if (typeof value === 'string') {
                bytes += value.length * 2;
            } else if (typeof value === 'number') {
                bytes += 8;
            } else if (typeof value === 'object' && value !== null && !list.includes(value)) {
                list.push(value);
                for (let key in value) {
                    stack.push(value[key]);
                }
            }
        }
        return bytes;
    }

    /**
     * Estimates parameter count of a TF.js model.
     */
    estimateParameters(model) {
        if (!model || !model.weights) return 0;
        let count = 0;
        model.weights.forEach(w => {
            count += w.shape.reduce((a, b) => a * b, 1);
        });
        return count;
    }

    formatBytes(bytes) {
        if (bytes === 0) return '0 Bytes';
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }
}
