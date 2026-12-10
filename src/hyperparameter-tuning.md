---
layout: base.njk
plotly: true
title: "Chapter 4: Optimizing Model Performance - Hyperparameter Tuning"
---

<div class="chapter-lead">
    <p>While model parameters (like the <code>θ</code> coefficients) are learned from the data during training, there is another class of parameters that are not. These are called <strong>hyperparameters</strong>, the "dials" and "knobs" that you, the practitioner, set <em>before</em> the training process begins to control the model's behavior.</p>
</div>

<!-- What are Hyperparameters? -->
<div class="card mb-8">
    <h3 class="text-xl font-bold text-gray-800 mb-4">What are Hyperparameters?</h3>
    <p class="text-gray-700 mb-4">Choosing the right hyperparameters is a critical step that often marks the difference between a high-performing, generalizable model and a useless one. Common examples include:</p>
    <ul class="list-disc list-inside space-y-2 text-gray-700">
        <li>The regularization strength <code>alpha</code> in Ridge or Lasso Regression.</li>
        <li>The inverse regularization strength <code>C</code> in Logistic Regression.</li>
        <li>The number of neighbors (<code>n_neighbors</code>) in a K-Nearest Neighbors model.</li>
        <li>The maximum depth of a tree (<code>max_depth</code>) in Decision Trees and Random Forests.</li>
        <li>The learning rate in a neural network.</li>
    </ul>
    <div class="alert-info mt-4">Finding the optimal set of hyperparameters is a process known as <strong>hyperparameter tuning</strong> or <strong>hyperparameter optimization</strong>.</div>
</div>

<!-- Interactive: validation curve -->
<div class="card demo-card">
    <h3>Interactive: Underfitting vs. Overfitting</h3>
    <p>The degree of a polynomial model is a classic hyperparameter. Increase it and the model becomes more flexible. Training error keeps dropping, but at some point the <strong>validation error</strong> starts rising again: the model is memorising noise. Tuning means finding the bottom of that validation curve.</p>
    <div id="vc-demo" class="interactive-demo not-prose">
        <div class="mb-4 flex flex-wrap items-end gap-4">
            <div class="min-w-[14rem] flex-1">
                <label class="demo-label" for="vc-degree">Polynomial degree = <span data-degree-value class="font-mono text-primary-700"></span></label>
                <input id="vc-degree" type="range" min="1" max="12" step="1" value="1" class="parameter-slider" data-degree>
                <div class="mt-1 flex justify-between text-xs text-slate-400"><span>simple</span><span>flexible</span></div>
            </div>
            <button type="button" class="btn-secondary btn-sm" data-new>🎲 New sample</button>
        </div>
        <div class="grid gap-4 md:grid-cols-2">
            <div>
                <p class="mb-1 text-center text-xs font-semibold uppercase tracking-wide text-slate-500">Model fit</p>
                <div data-fit class="h-[340px] w-full"></div>
            </div>
            <div>
                <p class="mb-1 text-center text-xs font-semibold uppercase tracking-wide text-slate-500">Validation curve</p>
                <div data-curve class="h-[340px] w-full"></div>
            </div>
        </div>
        <p class="demo-status mt-3" data-verdict></p>
    </div>
</div>
<script src="{{ '/assets/js/demos/validation-curve.js' | url }}"></script>

<!-- Search Strategies -->
<div class="card mb-8">
    <h3 class="text-2xl font-bold text-gray-800 mb-6">Strategies for Hyperparameter Tuning</h3>
    <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
        <div class="bg-gray-50 p-4 rounded-lg border border-gray-200">
            <h4 class="text-lg font-semibold text-gray-700">Grid Search</h4>
            <p class="text-sm text-gray-600 mb-2">An exhaustive search that systematically tries every possible combination of hyperparameter values you define in a "grid".</p>
            <p class="text-sm text-gray-600"><strong>Pro:</strong> Guarantees finding the best combination within the grid. <br><strong>Con:</strong> Suffers from the "curse of dimensionality"; becomes incredibly slow as you add more hyperparameters to tune.</p>
        </div>
        <div class="bg-gray-50 p-4 rounded-lg border border-gray-200">
            <h4 class="text-lg font-semibold text-gray-700">Random Search</h4>
            <p class="text-sm text-gray-600 mb-2">Instead of trying all combinations, it samples a fixed number of combinations randomly from the specified hyperparameter space.</p>
            <p class="text-sm text-gray-600"><strong>Pro:</strong> Often finds a better model in less time than grid search because it doesn't waste time on unimportant parameters. <br><strong>Con:</strong> No guarantee of finding the absolute best combination.</p>
        </div>
    </div>
     <div class="mt-4 border-t pt-4">
        <div  class="bg-gray-50 p-4 rounded-lg border border-gray-200">
                <h4 class="text-lg font-semibold text-gray-700">Bayesian Optimization</h4>
                <p class="text-sm text-gray-600">A "smarter" approach. It builds a probabilistic model of the relationship between hyperparameter values and model performance. It then uses this model to intelligently select the next set of hyperparameters to try, focusing on regions most likely to yield improvements.</p>
        </div>
    </div>
</div>

<!-- Interactive Search Strategy Demo -->
<div class="card mb-8">
    <h3 class="text-xl font-bold text-gray-800 mb-4">🎯 Interactive: Grid vs. Random Search</h3>
    <p class="text-gray-600 mb-4">Visualize how grid and random search explore a 2D hyperparameter space. The "mountain" represents model performance (higher is better). Notice how Random Search often finds a better peak with the same number of evaluations by exploring more widely.</p>
    <div class="grid grid-cols-1 md:grid-cols-4 gap-6 items-center">
        <div class="space-y-4">
            <div>
                <label class="block text-sm font-medium"># of Evaluations</label>
                <input id="eval-count" type="number" min="4" max="100" value="36" class="w-full p-2 border rounded">
                <p class="text-xs text-gray-500">For Grid, use perfect squares (e.g., 25, 36, 49).</p>
            </div>
            <div class="flex gap-2">
                <button id="run-grid" class="btn-primary w-1/2">Grid</button>
                <button id="run-random" class="btn-secondary w-1/2">Random</button>
            </div>
            <div class="p-3 bg-green-50 rounded text-center">
                <div class="text-sm text-green-800">Best Score Found</div>
                <div id="best-score" class="font-mono font-bold text-lg">—</div>
            </div>
        </div>
        <div class="md:col-span-3">
            <div id="search-space-plot" style="width:100%;height:320px;"></div>
        </div>
    </div>
</div>

<!-- Cross-Validation -->
<div class="card mb-8">
    <h3 class="text-2xl font-bold text-gray-800 mb-4">The Critical Role of Cross-Validation</h3>
    <p class="text-gray-700 mb-4">A critical problem arises during tuning: if we use our test set to evaluate each hyperparameter combination, we will inadvertently "leak" information from the test set into our model selection process. The hyperparameters we choose will be optimized for that <strong>specific</strong> test set, and our final performance estimate will be overly optimistic.</p>
    <div class="alert-warning"><strong>The Golden Rule:</strong> The test set must remain untouched until the very end, used only once for the final evaluation of the chosen model.</div>
    <p class="text-gray-700 my-4">The solution is <strong>K-Fold Cross-Validation</strong>. It provides a robust procedure for model evaluation and tuning by splitting the <strong>training set</strong> into smaller subsets.</p>

    <!-- K-Fold CV Diagram -->
    <div class="bg-gray-50 p-4 rounded-lg">
        <h4 class="font-semibold text-center mb-4">5-Fold Cross-Validation Process</h4>
        <div class="space-y-2 text-sm">
            <!-- Split 1 -->
            <div class="flex items-center gap-2">
                <div class="font-bold w-16">All Data</div>
                <div class="flex-1 grid grid-cols-6 gap-1 text-center">
                    <div class="bg-blue-200 p-2 rounded col-span-5">Training Set</div>
                    <div class="bg-red-200 p-2 rounded">Test Set (untouched)</div>
                </div>
            </div>
            <hr class="my-2">
            <!-- Iterations -->
            <div class="flex items-center gap-2">
                <div class="font-bold w-16">Iter 1</div>
                <div class="flex-1 grid grid-cols-6 gap-1 text-center">
                    <div class="bg-purple-300 p-1 rounded text-purple-800">Val</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                </div>
            </div>
             <div class="flex items-center gap-2">
                <div class="font-bold w-16">Iter 2</div>
                <div class="flex-1 grid grid-cols-6 gap-1 text-center">
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-purple-300 p-1 rounded text-purple-800">Val</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                    <div class="bg-green-300 p-1 rounded text-green-800">Train</div>
                </div>
            </div>
            <p class="text-center font-mono">... and so on for 5 iterations ...</p>
        </div>
        <p class="text-center text-sm mt-3">The final cross-validation score is the average performance across all 5 validation folds.</p>
    </div>
</div>

<!-- Summary -->
<div class="highlight">
    <h3 class="text-xl font-bold mb-2">Choosing a Search Strategy</h3>
    <ul class="space-y-2">
        <li><strong>Grid Search:</strong> Best for small, discrete search spaces. Guarantees finding the best combination within the grid but can be very slow.</li>
        <li><strong>Random Search:</strong> More efficient for larger search spaces and often finds a better model in less time. The preferred choice in most cases.</li>
        <li><strong>Bayesian Optimization:</strong> An intelligent search method that is often the most efficient for computationally expensive models (like deep neural networks). Libraries like <code>scikit-optimize</code> provide this.</li>
    </ul>
</div>

<div id="next-steps" class="chapter-recap">
    <h3>Next Steps</h3>
    <p>Now we can tune our models to perform better, but sometimes having unequal amount of samples per class can be a problem, up next: imbalanced data!</p>
</div>

<script>
document.addEventListener('DOMContentLoaded', () => {
    const plotDiv = document.getElementById('search-space-plot');
    const evalCountInput = document.getElementById('eval-count');
    const runGridBtn = document.getElementById('run-grid');
    const runRandomBtn = document.getElementById('run-random');
    const bestScoreSpan = document.getElementById('best-score');

    // Define a more interesting performance landscape function
    const performanceLandscape = (x, y) => {
        const term1 = Math.exp(-((x - 2)**2 + (y - 3)**2) / 2) * 0.95; // Main peak
        const term2 = Math.exp(-((x + 3)**2 + (y + 2)**2) / 3) * 0.8; // Secondary peak
        const term3 = Math.sin(x) * Math.cos(y) * 0.1; // Small ripples
        return (term1 + term2 + term3).toFixed(4);
    };

    let z_data = [];
    let x_range = Array.from({length: 101}, (_, i) => (i - 50) / 10);
    let y_range = Array.from({length: 101}, (_, i) => (i - 50) / 10);
    for (let i = 0; i < x_range.length; i++) {
        let row = [];
        for (let j = 0; j < y_range.length; j++) {
            row.push(performanceLandscape(x_range[j], y_range[i]));
        }
        z_data.push(row);
    }

    const baseLayout = {
        title: 'Hyperparameter Performance Landscape',
        xaxis: { title: 'Hyperparameter 1 (e.g., C)' },
        yaxis: { title: 'Hyperparameter 2 (e.g., gamma)' },
        margin: { t: 40, r: 10, b: 40, l: 50 },
        autosize: true
    };
    
    const contourTrace = {
        z: z_data,
        x: x_range,
        y: y_range,
        type: 'contour',
        colorscale: 'Viridis',
        contours: { coloring: 'heatmap', showlines: false, showlabels: false },
        line: { width: 0 }
    };

    function runSearch(isGrid) {
        const n_evals = parseInt(evalCountInput.value);
        let points_x = [];
        let points_y = [];
        let bestScore = -Infinity;

        if (isGrid) {
            const grid_size = Math.round(Math.sqrt(n_evals));
            const total_grid_points = grid_size * grid_size;
            const x_steps = Array.from({length: grid_size}, (_, i) => -5 + (10 * i / (grid_size - 1)));
            const y_steps = Array.from({length: grid_size}, (_, i) => -5 + (10 * i / (grid_size - 1)));
            let all_x = [];
            let all_y = [];
            for (let x of x_steps) {
                for (let y of y_steps) {
                    all_x.push(x);
                    all_y.push(y);
                }
            }
            // Only use up to n_evals points for fair comparison
            points_x = all_x.slice(0, n_evals);
            points_y = all_y.slice(0, n_evals);

            // Optionally, warn if not a perfect square
            if (total_grid_points !== n_evals) {
                // You can show a warning to the user here if desired
                // e.g., alert('Grid search uses ' + total_grid_points + ' points; only the first ' + n_evals + ' are used.');
            }
        } else {
            for (let i = 0; i < n_evals; i++) {
                points_x.push(Math.random() * 10 - 5);
                points_y.push(Math.random() * 10 - 5);
            }
        }
        
        const scores = points_x.map((x, i) => parseFloat(performanceLandscape(x, points_y[i])));
        bestScore = Math.max(...scores);

        const pointsTrace = {
            x: points_x,
            y: points_y,
            mode: 'markers',
            type: 'scatter',
            marker: { color: '#ef4444', size: 8, symbol: 'x' }
        };

        Plotly.newPlot(plotDiv, [contourTrace, pointsTrace], baseLayout);
        bestScoreSpan.textContent = bestScore;
    }

    runGridBtn.addEventListener('click', () => runSearch(true));
    runRandomBtn.addEventListener('click', () => runSearch(false));
    
    // Initial plot
    Plotly.newPlot(plotDiv, [contourTrace], baseLayout);
});
</script>
