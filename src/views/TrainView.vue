<script setup lang="ts">
import { ref, computed, reactive } from 'vue'
import { RouterLink } from 'vue-router'
import * as tf from '@tensorflow/tfjs'
import * as tfvis from '@tensorflow/tfjs-vis'
import { useModelStore } from '@/stores/modelStore'

const store = useModelStore()

// ── Dataset ──────────────────────────────────────────────────────────────────
const rawRows = ref<Record<string, string>[]>([])
const columns = ref<string[]>([])
const featureCols = ref<string[]>([])
const targetCol = ref<string>('')
const parseError = ref('')
const loadingsample = ref(false)

function parseCsv(text: string) {
  const lines = text.trim().split(/\r?\n/)
  if (lines.length < 2) { parseError.value = 'CSV needs at least a header + one row.'; return }
  // Strip surrounding quotes from header names
  const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''))
  const rows = lines.slice(1).map(line => {
    const vals = line.split(',')
    return Object.fromEntries(headers.map((h, i) => [h, vals[i]?.trim().replace(/^"|"$/g, '') ?? '']))
  })
  columns.value = headers
  rawRows.value = rows
  featureCols.value = []
  targetCol.value = ''
}

function onFileChange(e: Event) {
  const file = (e.target as HTMLInputElement).files?.[0]
  if (!file) return
  parseError.value = ''
  const reader = new FileReader()
  reader.onload = (ev) => parseCsv((ev.target?.result as string))
  reader.readAsText(file)
}

async function loadSampleDataset() {
  parseError.value = ''
  loadingsample.value = true
  try {
    const res = await fetch('/kc_house_data.csv')
    if (!res.ok) throw new Error(`Failed to fetch sample dataset (${res.status})`)
    parseCsv(await res.text())
  } catch (err: unknown) {
    parseError.value = err instanceof Error ? err.message : String(err)
  } finally {
    loadingsample.value = false
  }
}

// ── Hyperparameters ───────────────────────────────────────────────────────────
const hp = reactive({
  learningRate: 0.1,
  epochs: 100,
  batchSize: 32,
  validationSplit: 0.2,
})

// ── Training state ────────────────────────────────────────────────────────────
const isTraining = ref(false)
const currentEpoch = ref(0)
const trainError = ref('')
const chartContainer = ref<HTMLElement | null>(null)
const scatterContainer = ref<HTMLElement | null>(null)

// Accumulated series data for the visor charts
const trainLossValues: Array<{ x: number; y: number }> = []
const valLossValues: Array<{ x: number; y: number }> = []

interface TrainResult {
  r2: number
  rmse: number
  finalLoss: number
  finalValLoss: number
}
const result = ref<TrainResult | null>(null)

interface Diagnostic {
  type: 'good' | 'warn' | 'bad' | 'info'
  title: string
  body: string
}

const diagnostics = computed<Diagnostic[]>(() => {
  if (!result.value) return []
  const { r2, finalLoss, finalValLoss } = result.value
  const notes: Diagnostic[] = []
  const ratio = finalValLoss / (finalLoss + 1e-10)

  // ── Overfit ───────────────────────────────────────────────────────────────
  if (ratio > 3) {
    notes.push({
      type: 'bad',
      title: 'Likely overfitting',
      body: `Validation loss (${finalValLoss.toFixed(5)}) is ${ratio.toFixed(1)}× higher than train loss (${finalLoss.toFixed(5)}). The model has memorised the training data and does not generalise well. Try reducing epochs, adding more data, or simplifying the model.`,
    })
  } else if (ratio > 1.8) {
    notes.push({
      type: 'warn',
      title: 'Possible overfitting',
      body: `Validation loss is ${ratio.toFixed(1)}× train loss — a moderate gap. Watch the loss curves: if val loss stops decreasing or rises while train loss keeps falling, stop training earlier.`,
    })
  }

  // ── Underfit ──────────────────────────────────────────────────────────────
  if (r2 < 0) {
    notes.push({
      type: 'bad',
      title: 'Model is worse than predicting the mean',
      body: `R² is negative (${r2.toFixed(4)}). The model has not learned anything useful. Check that your feature and target columns contain numeric data and that the right columns are selected.`,
    })
  } else if (r2 < 0.3 && ratio <= 1.8) {
    notes.push({
      type: 'warn',
      title: 'Likely underfitting',
      body: `R² is ${r2.toFixed(4)} — the model explains less than 30% of the variance and both losses are high. Try adding more relevant feature columns, increasing epochs, or adjusting the learning rate.`,
    })
  }

  // ── Good fit ──────────────────────────────────────────────────────────────
  if (r2 >= 0.7 && ratio <= 1.5) {
    notes.push({
      type: 'good',
      title: 'Good fit',
      body: `R² of ${r2.toFixed(4)} with train/val loss closely matched. The model generalises well to unseen data.`,
    })
  } else if (r2 >= 0.5 && ratio <= 1.5) {
    notes.push({
      type: 'info',
      title: 'Moderate fit',
      body: `R² is ${r2.toFixed(4)}. The model is learning but there is room to improve. Adding more correlated features or running more epochs may help.`,
    })
  }

  // ── Val loss still decreasing hint ────────────────────────────────────────
  if (valLossValues.length >= 5) {
    const last5 = valLossValues.slice(-5)
    const stillDecreasing = last5[0].y - last5[4].y > 0.001
    if (stillDecreasing && ratio <= 1.8) {
      notes.push({
        type: 'info',
        title: 'Val loss still decreasing',
        body: 'Validation loss was still dropping at the end of training. Consider increasing the number of epochs to squeeze out more performance.',
      })
    }
  }

  return notes
})

// Cycle: none → feature → target → none
function cycleRole(col: string) {
  const role = colRole(col)
  if (role === 'none') {
    featureCols.value.push(col)
  } else if (role === 'feature') {
    featureCols.value.splice(featureCols.value.indexOf(col), 1)
    if (targetCol.value) {
      // Clear old target badge so only one target exists
    }
    targetCol.value = col
  } else {
    // target → none
    targetCol.value = ''
  }
}

function colRole(col: string): 'feature' | 'target' | 'none' {
  if (featureCols.value.includes(col)) return 'feature'
  if (targetCol.value === col) return 'target'
  return 'none'
}

const canTrain = computed(() =>
  rawRows.value.length > 0 &&
  featureCols.value.length > 0 &&
  targetCol.value !== ''
)

// Min-max normalise a tensor; returns norm tensor + min + max scalars/vectors
function minMaxNorm(tensor: tf.Tensor, prevMin?: tf.Tensor, prevMax?: tf.Tensor) {
  const min = prevMin ?? tensor.min(0)
  const max = prevMax ?? tensor.max(0)
  const norm = tensor.sub(min).div(max.sub(min).add(1e-8))
  return { norm, min, max }
}

async function renderLossChart() {
  if (!chartContainer.value) return
  await tfvis.render.linechart(
    chartContainer.value,
    {
      values: [trainLossValues, valLossValues],
      series: ['Train Loss', 'Val Loss'],
    },
    {
      xLabel: 'Epoch',
      yLabel: 'MSE Loss',
      width: chartContainer.value.clientWidth || 520,
      height: 260,
    }
  )
}

async function renderScatter(
  model: tf.Sequential,
  xRaw: tf.Tensor2D,
  yRaw: tf.Tensor1D,
  xMin: tf.Tensor,
  xMax: tf.Tensor,
  yMin: tf.Tensor,
  yMax: tf.Tensor,
) {
  if (!scatterContainer.value || featureCols.value.length !== 1) return

  // Original data points
  const xData = Array.from(await xRaw.data())
  const yData = Array.from(await yRaw.data())
  const originalPoints = xData.map((x, i) => ({ x, y: yData[i] }))

  // Prediction line: 100 evenly-spaced normalised inputs → denormalised output
  const [predXs, predYs] = tf.tidy(() => {
    const normXs = tf.linspace(0, 1, 100).reshape([100, 1]) as tf.Tensor2D
    const normYs = model.predict(normXs) as tf.Tensor
    const xs = normXs.mul((xMax as tf.Tensor1D).sub(xMin as tf.Tensor1D)).add(xMin as tf.Tensor1D)
    const ys = normYs.mul(yMax.sub(yMin)).add(yMin)
    return [Array.from(xs.dataSync()), Array.from(ys.dataSync())]
  })
  const predPoints = predXs.map((x, i) => ({ x, y: predYs[i] }))

  await tfvis.render.scatterplot(
    scatterContainer.value,
    { values: [originalPoints, predPoints], series: [featureCols.value[0], 'Predicted'] },
    {
      xLabel: featureCols.value[0],
      yLabel: targetCol.value,
      width: scatterContainer.value.clientWidth || 520,
      height: 280,
    }
  )
}

async function startTraining() {
  if (!canTrain.value) return
  trainError.value = ''
  trainLossValues.length = 0
  valLossValues.length = 0
  currentEpoch.value = 0
  result.value = null
  isTraining.value = true

  try {
    // ── Build tensors ──────────────────────────────────────────────────────
    const featureData = rawRows.value.map(row =>
      featureCols.value.map(col => parseFloat(row[col]))
    )
    const targetData = rawRows.value.map(row => parseFloat(row[targetCol.value]))

    const xRaw = tf.tensor2d(featureData) as tf.Tensor2D
    const yRaw = tf.tensor1d(targetData) as tf.Tensor1D

    // ── Min-max normalisation (matches original) ───────────────────────────
    const { norm: xNorm, min: xMin, max: xMax } = minMaxNorm(xRaw)
    const yRaw2d = yRaw.reshape([-1, 1])
    const { norm: yNorm2d, min: yMin, max: yMax } = minMaxNorm(yRaw2d)
    const yNorm = yNorm2d.reshape([-1]) as tf.Tensor1D

    // Persist params for prediction page
    store.setNormalization({
      xMin: Array.from(await (xMin as tf.Tensor1D).data()),
      xMax: Array.from(await (xMax as tf.Tensor1D).data()),
      yMin: (await yMin.data())[0],
      yMax: (await yMax.data())[0],
      featureCols: [...featureCols.value],
    })

    // ── Model (matches original: hidden 20 sigmoid + output linear) ────────
    const model = tf.sequential()
    model.add(tf.layers.dense({
      units: 20,
      activation: 'sigmoid',
      inputShape: [featureCols.value.length],
    }))
    model.add(tf.layers.dense({ units: 1, activation: 'linear' }))
    model.compile({
      optimizer: tf.train.sgd(hp.learningRate),
      loss: 'meanSquaredError',
    })

    // ── Train ──────────────────────────────────────────────────────────────
    await model.fit(xNorm, yNorm, {
      epochs: hp.epochs,
      batchSize: hp.batchSize,
      validationSplit: hp.validationSplit,
      shuffle: true,
      callbacks: {
        onEpochEnd: async (epoch, logs) => {
          currentEpoch.value = epoch + 1
          trainLossValues.push({ x: epoch + 1, y: logs?.loss ?? 0 })
          valLossValues.push({ x: epoch + 1, y: logs?.val_loss ?? 0 })
          await renderLossChart()
          await tf.nextFrame()
        },
      },
    })

    // ── Post-training metrics ──────────────────────────────────────────────
    // Proper R²: 1 - SS_res/SS_tot (works with any normalization)
    const r2Val = tf.tidy(() => {
      const yPredNorm = model.predict(xNorm) as tf.Tensor
      const ssTot = yNorm.sub(yNorm.mean()).square().sum()
      const ssRes = yNorm.sub(yPredNorm.reshape([-1])).square().sum()
      return 1 - (ssRes.dataSync()[0] / ssTot.dataSync()[0])
    })

    const finalLoss = trainLossValues[trainLossValues.length - 1]?.y ?? 0
    const finalValLoss = valLossValues[valLossValues.length - 1]?.y ?? 0

    // RMSE in original units: sqrt(MSE_norm) * (yMax - yMin)
    const yRange = (await yMax.data())[0] - (await yMin.data())[0]
    const rmse = Math.sqrt(finalLoss) * yRange

    result.value = { r2: r2Val, rmse, finalLoss, finalValLoss }
    store.setModel(model)

    // Scatter plot (only meaningful for single-feature models)
    await renderScatter(model, xRaw, yRaw, xMin, xMax, yMin, yMax)

    tf.dispose([xRaw, yRaw, xNorm, yNorm, xMin, xMax, yMin, yMax, yRaw2d, yNorm2d])
  } catch (err: unknown) {
    trainError.value = err instanceof Error ? err.message : String(err)
  } finally {
    isTraining.value = false
  }
}
</script>

<template>
  <div class="train-page">
    <h1 class="page-title">Train Model</h1>
    <p class="page-subtitle">Upload a CSV dataset, map columns, then train a linear regression model in-browser.</p>

    <!-- Step 1: Upload -->
    <section class="card">
      <h2 class="card-title"><span class="step-num">1</span> Load Dataset</h2>
      <label class="file-drop">
        <input type="file" accept=".csv" @change="onFileChange" />
        <div class="file-drop-inner">
          <div class="file-drop-text">
            <span>Drop a CSV file here or <u>browse</u></span>
            <small>First row must be column headers</small>
          </div>
        </div>
      </label>
      <div class="or-divider"><span>or</span></div>

      <button class="btn-sample" :disabled="loadingsample" @click="loadSampleDataset">
        {{ loadingsample ? 'Loading…' : 'Use sample dataset (KC House Data)' }}
      </button>

      <p v-if="parseError" class="error-text">{{ parseError }}</p>
      <p v-if="rawRows.length" class="success-text">
        Loaded {{ rawRows.length.toLocaleString() }} rows &times; {{ columns.length }} columns.
      </p>
    </section>

    <!-- Step 2: Column mapping -->
    <section v-if="rawRows.length" class="card">
      <h2 class="card-title"><span class="step-num">2</span> Map Columns</h2>
      <p class="hint">
        Click a column to cycle its role:
        <span class="badge-legend none">unset</span> →
        <span class="badge-legend feature">feature</span> →
        <span class="badge-legend target">target</span>
      </p>

      <div class="col-grid">
        <div
          v-for="col in columns"
          :key="col"
          class="col-badge"
          :class="colRole(col)"
          @click="cycleRole(col)"
        >
          <span class="col-name">{{ col }}</span>
          <span v-if="colRole(col) !== 'none'" class="col-role-label">{{ colRole(col) }}</span>
        </div>
      </div>

      <div v-if="featureCols.length && targetCol" class="col-summary">
        Features: <strong>{{ featureCols.join(', ') }}</strong> → Target: <strong>{{ targetCol }}</strong>
      </div>
    </section>

    <!-- Step 3: Hyperparameters -->
    <section v-if="rawRows.length" class="card">
      <h2 class="card-title"><span class="step-num">3</span> Hyperparameters</h2>
      <div class="hp-grid">
        <label class="hp-field">
          <span>Learning Rate</span>
          <input v-model.number="hp.learningRate" type="number" step="0.01" min="0.0001" max="1" class="input" />
        </label>
        <label class="hp-field">
          <span>Epochs</span>
          <input v-model.number="hp.epochs" type="number" step="10" min="1" max="5000" class="input" />
        </label>
        <label class="hp-field">
          <span>Batch Size</span>
          <input v-model.number="hp.batchSize" type="number" step="8" min="1" max="1024" class="input" />
        </label>
        <label class="hp-field">
          <span>Validation Split</span>
          <input v-model.number="hp.validationSplit" type="number" step="0.05" min="0" max="0.5" class="input" />
        </label>
      </div>
    </section>

    <!-- Step 4: Train -->
    <section v-if="rawRows.length" class="card">
      <h2 class="card-title"><span class="step-num">4</span> Train</h2>

      <button
        class="btn-train"
        :disabled="!canTrain || isTraining"
        @click="startTraining"
      >
        {{ isTraining ? `Training… epoch ${currentEpoch} / ${hp.epochs}` : 'Start Training' }}
      </button>

      <p v-if="trainError" class="error-text">{{ trainError }}</p>

      <!-- tfjs-vis loss chart -->
      <div v-show="currentEpoch > 0" ref="chartContainer" class="visor-chart"></div>

      <!-- Scatter plot — only shown for single-feature models -->
      <template v-if="result && featureCols.length === 1">
        <h3 class="chart-heading">{{ featureCols[0] }} vs {{ targetCol }}</h3>
        <div ref="scatterContainer" class="visor-chart"></div>
      </template>

      <div v-if="result" class="results-grid">
        <div class="result-tile">
          <div class="result-tile-label">R²</div>
          <div class="result-tile-value" :class="result.r2 >= 0.7 ? 'good' : result.r2 >= 0.4 ? 'ok' : 'poor'">
            {{ result.r2.toFixed(4) }}
          </div>
          <div class="result-tile-hint">1 = perfect · 0 = no better than mean</div>
        </div>
        <div class="result-tile">
          <div class="result-tile-label">RMSE (original units)</div>
          <div class="result-tile-value">{{ result.rmse.toLocaleString(undefined, { maximumFractionDigits: 2 }) }}</div>
          <div class="result-tile-hint">average error in the target's original scale</div>
        </div>
        <div class="result-tile">
          <div class="result-tile-label">Train Loss</div>
          <div class="result-tile-value muted">{{ result.finalLoss.toFixed(6) }}</div>
          <div class="result-tile-hint">final MSE on training data (min-max scale)</div>
        </div>
        <div class="result-tile">
          <div class="result-tile-label">Val Loss</div>
          <div class="result-tile-value muted">{{ result.finalValLoss.toFixed(6) }}</div>
          <div class="result-tile-hint">final MSE on held-out validation data</div>
        </div>
        <RouterLink to="/predict" class="btn-predict-link">Go to Predict &rarr;</RouterLink>
      </div>

      <!-- Diagnostics -->
      <div v-if="diagnostics.length" class="diagnostics">
        <h3 class="diagnostics-heading">Model Evaluation</h3>
        <div
          v-for="(note, i) in diagnostics"
          :key="i"
          class="diagnostic-note"
          :class="note.type"
        >
          <div class="note-icon">
          </div>
          <div class="note-content">
            <div class="note-title">{{ note.title }}</div>
            <div class="note-body">{{ note.body }}</div>
          </div>
        </div>
      </div>
    </section>
  </div>
</template>

<style scoped>
.train-page {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
}

.page-title {
  font-size: 1.8rem;
  font-weight: 800;
}

.page-subtitle {
  color: var(--color-text-muted);
  font-size: 0.95rem;
  margin-top: -1rem;
}

.card {
  background: var(--color-surface);
  border: 1px solid var(--color-border);
  border-radius: var(--radius);
  padding: 1.5rem;
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.card-title {
  font-size: 1rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  gap: 0.6rem;
}

.step-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 24px;
  height: 24px;
  border-radius: 50%;
  background: var(--color-accent);
  color: #fff;
  font-size: 0.8rem;
  font-weight: 700;
}

/* File drop */
.file-drop input[type='file'] {
  display: none;
}

.file-drop {
  cursor: pointer;
}

.file-drop-inner {
  display: flex;
  align-items: center;
  gap: 1rem;
  border: 2px dashed var(--color-border);
  border-radius: var(--radius);
  padding: 1.5rem;
  transition: border-color 0.15s;
}

.file-drop:hover .file-drop-inner {
  border-color: var(--color-accent);
}

.file-drop-icon {
  font-size: 2rem;
}

.file-drop-text {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  font-size: 0.9rem;
  color: var(--color-text-muted);
}

.file-drop-text u {
  color: var(--color-accent);
}

.file-drop-text small {
  font-size: 0.78rem;
}

.or-divider {
  display: flex;
  align-items: center;
  gap: 0.75rem;
  color: var(--color-text-muted);
  font-size: 0.8rem;
}

.or-divider::before,
.or-divider::after {
  content: '';
  flex: 1;
  height: 1px;
  background: var(--color-border);
}

.btn-sample {
  align-self: flex-start;
  padding: 0.45rem 1rem;
  border-radius: 7px;
  font-size: 0.88rem;
  font-weight: 500;
  border: 1px solid var(--color-border);
  background: var(--color-surface-2);
  color: var(--color-text);
  transition: border-color 0.15s, color 0.15s;
}

.btn-sample:not(:disabled):hover {
  border-color: var(--color-accent);
  color: var(--color-accent);
}

.btn-sample:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

/* Column badges */
.hint {
  font-size: 0.85rem;
  color: var(--color-text-muted);
}

.col-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}

.col-badge {
  display: flex;
  align-items: center;
  gap: 0.3rem;
  padding: 0.35rem 0.7rem;
  border-radius: 6px;
  border: 1px solid var(--color-border);
  background: var(--color-surface-2);
  cursor: pointer;
  font-size: 0.85rem;
  transition: border-color 0.12s, background 0.12s;
  user-select: none;
}

.col-badge:hover {
  border-color: var(--color-accent);
}

.col-badge.feature {
  border-color: var(--color-accent);
  background: rgba(108, 99, 255, 0.15);
  color: var(--color-accent);
}

.col-badge.target {
  border-color: var(--color-accent-2);
  background: rgba(66, 211, 146, 0.12);
  color: var(--color-accent-2);
}

.col-role-label {
  font-size: 0.7rem;
  font-weight: 700;
  text-transform: uppercase;
}

.badge-legend {
  display: inline-block;
  padding: 0.15rem 0.5rem;
  border-radius: 4px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid var(--color-border);
}

.badge-legend.none {
  color: var(--color-text-muted);
}

.badge-legend.feature {
  border-color: var(--color-accent);
  background: rgba(108, 99, 255, 0.15);
  color: var(--color-accent);
}

.badge-legend.target {
  border-color: var(--color-accent-2);
  background: rgba(66, 211, 146, 0.12);
  color: var(--color-accent-2);
}

.col-summary {
  font-size: 0.85rem;
  color: var(--color-text-muted);
}

/* Hyperparameters */
.hp-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
}

.hp-field {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
  font-size: 0.85rem;
  color: var(--color-text-muted);
}

.input {
  background: var(--color-surface-2);
  border: 1px solid var(--color-border);
  border-radius: 6px;
  color: var(--color-text);
  padding: 0.4rem 0.65rem;
  font-size: 0.9rem;
  width: 130px;
}

/* Train button */
.btn-train {
  align-self: flex-start;
  padding: 0.65rem 1.75rem;
  border-radius: 8px;
  font-size: 0.95rem;
  font-weight: 600;
  border: none;
  background: var(--color-accent);
  color: #fff;
  transition: opacity 0.15s;
}

.btn-train:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.btn-train:not(:disabled):hover {
  opacity: 0.85;
}

.chart-heading {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--color-text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

/* tfjs-vis chart container */
.visor-chart {
  width: 100%;
  border-radius: 8px;
  overflow: hidden;
  background: var(--color-surface-2);
  border: 1px solid var(--color-border);
}

/* Override visor's default light-mode canvas background */
.visor-chart :deep(canvas) {
  border-radius: 6px;
}

.visor-chart :deep(.vz-tooltip) {
  font-size: 0.78rem;
}

/* Results */
.results-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
  align-items: flex-start;
}

.result-tile {
  background: var(--color-surface-2);
  border: 1px solid var(--color-border);
  border-radius: 8px;
  padding: 0.9rem 1.1rem;
  min-width: 170px;
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}

.result-tile-label {
  font-size: 0.75rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--color-text-muted);
}

.result-tile-value {
  font-size: 1.6rem;
  font-weight: 800;
  color: var(--color-accent-2);
}

.result-tile-value.good { color: var(--color-success); }
.result-tile-value.ok   { color: #facc15; }
.result-tile-value.poor { color: var(--color-danger); }
.result-tile-value.muted { font-size: 1.1rem; color: var(--color-text-muted); }

.result-tile-hint {
  font-size: 0.72rem;
  color: var(--color-text-muted);
  line-height: 1.4;
}

.btn-predict-link {
  align-self: flex-end;
  padding: 0.6rem 1.3rem;
  border-radius: 8px;
  background: var(--color-accent);
  color: #fff;
  font-weight: 600;
  font-size: 0.9rem;
  transition: opacity 0.15s;
}

.btn-predict-link:hover {
  opacity: 0.85;
}

.inline-link {
  color: var(--color-accent);
  font-weight: 600;
}

.inline-link:hover {
  text-decoration: underline;
}

/* Diagnostics */
.diagnostics {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.diagnostics-heading {
  font-size: 0.8rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--color-text-muted);
}

.diagnostic-note {
  display: flex;
  gap: 0.9rem;
  padding: 0.9rem 1rem;
  border-radius: 8px;
  border: 1px solid;
}

.diagnostic-note.good   { border-color: #bbf7d0; background: #f0fdf4; }
.diagnostic-note.warn   { border-color: #fde68a; background: #fffbeb; }
.diagnostic-note.bad    { border-color: #fecaca; background: #fef2f2; }
.diagnostic-note.info   { border-color: #bfdbfe; background: #eff6ff; }

.note-icon {
  font-size: 1rem;
  font-weight: 700;
  flex-shrink: 0;
  margin-top: 1px;
}

.diagnostic-note.good .note-icon   { color: #16a34a; }
.diagnostic-note.warn .note-icon   { color: #d97706; }
.diagnostic-note.bad  .note-icon   { color: #dc2626; }
.diagnostic-note.info .note-icon   { color: #2563eb; }

.note-content {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
}

.note-title {
  font-size: 0.88rem;
  font-weight: 700;
}

.diagnostic-note.good .note-title  { color: #16a34a; }
.diagnostic-note.warn .note-title  { color: #d97706; }
.diagnostic-note.bad  .note-title  { color: #dc2626; }
.diagnostic-note.info .note-title  { color: #2563eb; }

.note-body {
  font-size: 0.84rem;
  color: var(--color-text-muted);
  line-height: 1.6;
}

.error-text {
  color: var(--color-danger);
  font-size: 0.88rem;
}

.success-text {
  color: var(--color-success);
  font-size: 0.88rem;
}
</style>
