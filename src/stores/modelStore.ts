import { ref } from 'vue'
import type * as tf from '@tensorflow/tfjs'

export interface NormParams {
  xMin: number[]
  xMax: number[]
  yMin: number
  yMax: number
  featureCols: string[]
}

const _model = ref<tf.Sequential | null>(null)
const _norm = ref<NormParams | null>(null)

export function useModelStore() {
  function setModel(m: tf.Sequential) {
    _model.value = m
  }

  function setNormalization(params: NormParams) {
    _norm.value = params
  }

  return {
    model: _model,
    norm: _norm,
    setModel,
    setNormalization,
  }
}
