import axios from 'axios'

// All requests go to /api/... which Vite proxies to http://localhost:8000/...
const client = axios.create({ baseURL: '/api' })

export async function predictImage(file, { conf, onProgress } = {}) {
  const form = new FormData()
  form.append('file', file)

  const params = {}
  if (conf !== undefined && conf !== null) params.conf = conf

  const response = await client.post('/predict', form, {
    params,
    responseType: 'blob',       // response body is a PNG image
    onUploadProgress: onProgress
  })

  // The annotated image comes back as blob
  const imageUrl = URL.createObjectURL(response.data)

  // Detection data comes back in a response header as JSON string
  const detectionsRaw = response.headers['x-detections']
  const detections = detectionsRaw ? JSON.parse(detectionsRaw) : []

  return { imageUrl, detections }
}

export async function getMetrics() {
  const { data } = await client.get('/metrics')
  return data
}

export async function getModels() {
  const { data } = await client.get('/models')
  return data
}