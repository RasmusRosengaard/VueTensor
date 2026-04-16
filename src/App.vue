<script setup lang="ts">
import { RouterLink, RouterView, useRoute } from 'vue-router'

const route = useRoute()

const navLinks = [
  { to: '/', label: 'Home' },
  { to: '/train', label: 'Train Model' },
  { to: '/predict', label: 'Predict' },
]
</script>

<template>
  <div class="layout">
    <nav class="navbar">
      <div class="nav-brand">
        VueTensor
      </div>
      <ul class="nav-links">
        <li v-for="link in navLinks" :key="link.to">
          <RouterLink
            :to="link.to"
            :class="{ active: route.path === link.to }"
          >
            {{ link.label }}
          </RouterLink>
        </li>
      </ul>
    </nav>

    <main class="main-content">
      <RouterView />
    </main>
  </div>
</template>

<style scoped>
.layout {
  display: flex;
  flex-direction: column;
  min-height: 100vh;
}

.navbar {
  display: flex;
  align-items: center;
  gap: 2rem;
  padding: 0 2rem;
  height: 60px;
  background: var(--color-surface);
  border-bottom: 1px solid var(--color-border);
  position: sticky;
  top: 0;
  z-index: 100;
}

.nav-brand {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 1.2rem;
  font-weight: 700;
  color: var(--color-accent);
  letter-spacing: 0.02em;
}

.brand-icon {
  font-size: 1.4rem;
}

.nav-links {
  display: flex;
  list-style: none;
  gap: 0.25rem;
}

.nav-links a {
  display: block;
  padding: 0.4rem 0.9rem;
  border-radius: 6px;
  font-size: 0.95rem;
  color: var(--color-text-muted);
  transition: color 0.15s, background 0.15s;
}

.nav-links a:hover {
  color: var(--color-text);
  background: var(--color-surface-2);
}

.nav-links a.active {
  color: var(--color-accent);
  background: rgba(37, 99, 235, 0.08);
}

.main-content {
  flex: 1;
  padding: 2rem;
  max-width: 1100px;
  width: 100%;
  margin: 0 auto;
}
</style>
