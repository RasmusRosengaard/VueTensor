<script setup lang="ts">
import { ref, computed } from 'vue'
import * as tf from '@tensorflow/tfjs'
import { useModelStore } from '@/stores/modelStore'

const store = useModelStore()

const inputValues = ref<Record<string, string>>({})
const prediction = ref<number | null>(null)
const predError = ref('')

const hasModel = computed(() => store.model.value !== null)
const featureCols = computed(() => store.norm.value?.featureCols ?? [])

function predict() {
  predError.value = ''
  prediction.value = null

  if (!store.model.value || !store.norm.value) {
    predError.value = 'No trained model found. Please train a model first.'
    return
  }

  const norm = store.norm.value

  const rawVals = norm.featureCols.map(col => {
    const v = parseFloat(inputValues.value[col] ?? '')
    if (isNaN(v)) throw new Error(`Invalid value for "${col}"`)
    return v
  })

  try {
    // Min-max normalise input, run model, denormalise output
    const xRaw = tf.tensor2d([rawVals])
    const xMin = tf.tensor1d(norm.xMin)
    const xMax = tf.tensor1d(norm.xMax)
    const xNorm = xRaw.sub(xMin).div(xMax.sub(xMin).add(1e-8))

    const yNormPred = (store.model.value.predict(xNorm) as tf.Tensor).dataSync()[0]
    const yPred = yNormPred * (norm.yMax - norm.yMin) + norm.yMin

    prediction.value = yPred
    tf.dispose([xRaw, xMin, xMax, xNorm])
  } catch (err: unknown) {
    predError.value = err instanceof Error ? err.message : String(err)
  }
}
</script>

<template>
  <div class="predict-page">
    <h1 class="page-title">Predict</h1>
    <p class="page-subtitle">Enter feature values and get a prediction from your trained model.</p>

    <div v-if="!hasModel" class="empty-state">
      <p>No model trained yet.</p>
      <RouterLink to="/train" class="btn-go">Train a model first &rarr;</RouterLink>
    </div>

    <template v-else>
      <section class="card">
        <h2 class="card-title">Feature Inputs</h2>

        <div class="inputs-grid">
          <label
            v-for="col in featureCols"
            :key="col"
            class="input-field"
          >
            <span class="input-label">{{ col }}</span>
            <input
              v-model="inputValues[col]"
              type="number"
              step="any"
              placeholder="0"
              class="input"
            />
          </label>
        </div>

        <button class="btn-predict" @click="predict">Run Prediction</button>
      </section>

      <section v-if="prediction !== null" class="card result-card">
        <div class="result-label">Predicted value</div>
        <div class="result-value">{{ prediction.toFixed(4) }}</div>
      </section>

      <p v-if="predError" class="error-text">{{ predError }}</p>
    </template>
  </div>
</template>

<style scoped>
.predict-page {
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
}

.inputs-grid {
  display: flex;
  flex-wrap: wrap;
  gap: 1rem;
}

.input-field {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}

.input-label {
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
  width: 150px;
}

.btn-predict {
  align-self: flex-start;
  padding: 0.65rem 1.75rem;
  border-radius: 8px;
  font-size: 0.95rem;
  font-weight: 600;
  border: none;
  background: var(--color-accent-2);
  color: #0f1117;
  transition: opacity 0.15s;
}

.btn-predict:hover {
  opacity: 0.85;
}

.result-card {
  border-color: var(--color-accent-2);
  align-items: flex-start;
}

.result-label {
  font-size: 0.85rem;
  color: var(--color-text-muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.result-value {
  font-size: 2.5rem;
  font-weight: 800;
  color: var(--color-accent-2);
  letter-spacing: -0.02em;
}

.empty-state {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 1rem;
  padding: 4rem 2rem;
  text-align: center;
  color: var(--color-text-muted);
}

.empty-icon {
  font-size: 3rem;
}

.btn-go {
  padding: 0.6rem 1.4rem;
  border-radius: 8px;
  background: var(--color-accent);
  color: #fff;
  font-weight: 600;
  font-size: 0.9rem;
  transition: opacity 0.15s;
}

.btn-go:hover {
  opacity: 0.85;
}

.error-text {
  color: var(--color-danger);
  font-size: 0.88rem;
}
</style>
