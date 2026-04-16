<script setup lang="ts">
import { RouterLink } from 'vue-router'

const steps = [
  {
    num: '01',
    title: 'Load a dataset',
    desc: 'Upload any CSV file. Select which columns act as inputs and which column is the target you want to predict.',
  },
  {
    num: '02',
    title: 'Configure training',
    desc: 'Set learning rate, epochs, batch size and validation split. The model trains entirely in your browser via WebGL.',
  },
  {
    num: '03',
    title: 'Evaluate and predict',
    desc: 'Inspect live loss curves, R², and RMSE. Then use the trained model to predict on new input values.',
  },
]
</script>

<template>
  <div class="home">
    <section class="hero">
      <p class="hero-label">TensorFlow.js · In-browser training</p>
      <h1 class="hero-title">Regression modelling<br />without a server</h1>
      <p class="hero-subtitle">
        Upload a CSV, map your features, and train a neural regression model directly in the browser.
        Supports single and multi-feature datasets. No data leaves your machine.
      </p>
      <div class="hero-actions">
        <RouterLink to="/train" class="btn btn-primary">Start training</RouterLink>
        <RouterLink to="/predict" class="btn btn-secondary">Predict</RouterLink>
      </div>
    </section>

    <section class="steps">
      <h2 class="section-title">How it works</h2>
      <div class="steps-grid">
        <div v-for="(step, i) in steps" :key="i" class="step-card">
          <span class="step-num">{{ step.num }}</span>
          <h3>{{ step.title }}</h3>
          <p>{{ step.desc }}</p>
        </div>
      </div>
    </section>

    <section class="info-cards">
      <div class="info-card">
        <h3>Runs locally</h3>
        <p>Training uses WebGL acceleration in TensorFlow.js. Your dataset is never uploaded anywhere.</p>
      </div>
      <div class="info-card">
        <h3>Multiple features</h3>
        <p>Select any number of numeric columns as inputs. Features are automatically min-max normalised before training.</p>
      </div>
      <div class="info-card">
        <h3>Live diagnostics</h3>
        <p>Train and validation loss update each epoch. Overfitting and underfitting are flagged automatically after training.</p>
      </div>
    </section>
  </div>
</template>

<style scoped>
.home {
  display: flex;
  flex-direction: column;
  gap: 5rem;
  padding-top: 2rem;
}

/* Hero */
.hero {
  max-width: 600px;
}

.hero-label {
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--color-text-muted);
  margin-bottom: 1.25rem;
}

.hero-title {
  font-size: clamp(2rem, 5vw, 3.2rem);
  font-weight: 700;
  line-height: 1.15;
  margin-bottom: 1.25rem;
  letter-spacing: -0.02em;
}

.hero-subtitle {
  font-size: 1rem;
  color: var(--color-text-muted);
  line-height: 1.75;
  margin-bottom: 2rem;
}

.hero-actions {
  display: flex;
  gap: 0.75rem;
  flex-wrap: wrap;
}

.btn {
  padding: 0.6rem 1.4rem;
  border-radius: 6px;
  font-size: 0.9rem;
  font-weight: 600;
  border: none;
  transition: opacity 0.15s;
}

.btn:hover { opacity: 0.8; }

.btn-primary {
  background: var(--color-accent);
  color: #fff;
}

.btn-secondary {
  background: transparent;
  color: var(--color-text);
  border: 1px solid var(--color-border);
}

/* Steps */
.section-title {
  font-size: 0.8rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  color: var(--color-text-muted);
  margin-bottom: 1.5rem;
}

.steps-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 1px;
  background: var(--color-border);
  border: 1px solid var(--color-border);
  border-radius: var(--radius);
  overflow: hidden;
}

.step-card {
  background: var(--color-surface);
  padding: 1.5rem;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.step-num {
  font-size: 0.75rem;
  font-weight: 700;
  color: var(--color-accent);
  letter-spacing: 0.05em;
}

.step-card h3 {
  font-size: 0.95rem;
  font-weight: 700;
}

.step-card p {
  font-size: 0.875rem;
  color: var(--color-text-muted);
  line-height: 1.65;
}

/* Info cards */
.info-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
  gap: 1rem;
}

.info-card {
  padding: 1.25rem 1.25rem;
  border-top: 2px solid var(--color-border);
}

.info-card h3 {
  font-size: 0.9rem;
  font-weight: 700;
  margin-bottom: 0.5rem;
}

.info-card p {
  font-size: 0.85rem;
  color: var(--color-text-muted);
  line-height: 1.65;
}
</style>
