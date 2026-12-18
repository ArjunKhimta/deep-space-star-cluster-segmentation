import { useEffect, useState } from 'react'
import { getMetrics } from '../api/client'
import {
  BarChart, Bar, XAxis, YAxis, Tooltip,
  ResponsiveContainer, Cell
} from 'recharts'

const COLORS = {
  precision: '#6366f1',
  recall:    '#14b8a6',
  f1_score:  '#f59e0b',
  mAP50:     '#10b981',
  mAP50_95:  '#8b5cf6'
}

export default function MetricsPage() {
  const [data,    setData]    = useState(null)
  const [loading, setLoading] = useState(true)
  const [error,   setError]   = useState(null)

  useEffect(() => {
    getMetrics()
      .then(setData)
      .catch(() => setError('Could not load metrics. Is the backend running?'))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <p className="text-gray-400">Loading metrics...</p>
  if (error)   return <p className="text-red-400">{error}</p>
  if (!data?.available) return (
    <div className="space-y-2">
      <h1 className="text-2xl font-semibold text-white">Model Metrics</h1>
      <p className="text-gray-400">{data?.message}</p>
      <p className="text-sm text-gray-500">
        Run: <code className="bg-gray-800 px-2 py-1 rounded">
          python src/evaluate.py --model star_cluster_segmentation/exp/weights/best.pt --data configs/deepspace.yaml --output evaluation_results
        </code>
      </p>
    </div>
  )

  const m = data.metrics
  const chartData = [
    { name: 'Precision', value: m.precision  || 0 },
    { name: 'Recall',    value: m.recall      || 0 },
    { name: 'F1',        value: m.f1_score    || 0 },
    { name: 'mAP50',     value: m.mAP50       || 0 },
    { name: 'mAP50-95',  value: m.mAP50_95    || 0 },
  ]

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-2xl font-semibold text-white">Model Metrics</h1>
        <p className="text-sm text-gray-500 mt-1">
          Evaluated on: {data.evaluation_timestamp?.slice(0, 10)}
        </p>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-5 gap-3">
        {chartData.map(d => (
          <div key={d.name} className="bg-gray-900 border border-gray-800 rounded-lg p-4">
            <p className="text-xs text-gray-500 mb-1">{d.name}</p>
            <p className="text-xl font-semibold text-white">
              {(d.value * 100).toFixed(1)}%
            </p>
          </div>
        ))}
      </div>

      {/* Bar chart */}
      <div className="bg-gray-900 border border-gray-800 rounded-lg p-6">
        <ResponsiveContainer width="100%" height={280}>
          <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
            <XAxis dataKey="name" tick={{ fill: '#9ca3af', fontSize: 12 }} />
            <YAxis domain={[0, 1]} tick={{ fill: '#9ca3af', fontSize: 12 }} />
            <Tooltip
              formatter={v => `${(v * 100).toFixed(2)}%`}
              contentStyle={{ background: '#111827', border: '1px solid #374151' }}
            />
            <Bar dataKey="value" radius={[4, 4, 0, 0]}>
              {chartData.map((_, i) => (
                <Cell key={i} fill={Object.values(COLORS)[i]} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}