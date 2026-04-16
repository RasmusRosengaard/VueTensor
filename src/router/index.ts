import { createRouter, createWebHistory } from 'vue-router'
import HomeView from '@/views/HomeView.vue'
import TrainView from '@/views/TrainView.vue'
import PredictView from '@/views/PredictView.vue'

const router = createRouter({
  history: createWebHistory(import.meta.env.BASE_URL),
  routes: [
    { path: '/', name: 'home', component: HomeView },
    { path: '/train', name: 'train', component: TrainView },
    { path: '/predict', name: 'predict', component: PredictView },
  ],
})

export default router
