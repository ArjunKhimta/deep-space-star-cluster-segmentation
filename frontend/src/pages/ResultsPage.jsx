import { useLocation, useNavigate } from 'react-router-dom'

export default function ResultsPage() {
  const { state }  = useLocation()
  const navigate   = useNavigate()

  if (!state?.annotatedUrl) {
    navigate('/')
    return null
  }

  const { originalUrl, annotatedUrl, detections, filename, conf } = state

  function downloadImage() {
    const a = document.createElement('a')
    a.href = annotatedUrl
    a.download = `detected_${filename}`
    a.click()
  }

  function downloadJson() {
    const payload = {
      filename,
      confidence_threshold: conf ?? null,
      detection_count: detections.length,
      detections,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url  = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${filename.replace(/\.[^.]+$/, '')}_detections.json`
    a.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-semibold text-white">Results — {filename}</h1>
        <button
          onClick={() => navigate('/')}
          className="text-sm text-gray-400 hover:text-white border border-gray-700
                     hover:border-gray-500 px-3 py-1 rounded transition"
        >
          Try another image
        </button>
      </div>

      {conf !== undefined && (
        <p className="text-xs text-gray-500">
          Confidence threshold: <span className="font-mono text-gray-300">{conf.toFixed(2)}</span>
        </p>
      )}

      {/* Side by side viewer */}
      <div className="grid grid-cols-2 gap-4">
        <div>
          <p className="text-xs text-gray-400 mb-2">Original</p>
          <img src={originalUrl}  className="rounded-lg w-full" alt="original" />
        </div>
        <div>
          <p className="text-xs text-gray-400 mb-2">Detected — {detections.length} cluster(s)</p>
          <img src={annotatedUrl} className="rounded-lg w-full" alt="detected" />
        </div>
      </div>

      {/* Detections table */}
      {detections.length > 0 && (
        <div>
          <h2 className="text-lg font-medium text-white mb-3">Detections</h2>
          <table className="w-full text-sm text-gray-300 border-collapse">
            <thead>
              <tr className="border-b border-gray-700 text-gray-400">
                <th className="text-left py-2">#</th>
                <th className="text-left py-2">Class</th>
                <th className="text-left py-2">Confidence</th>
                <th className="text-left py-2">Bounding box</th>
              </tr>
            </thead>
            <tbody>
              {detections.map((d, i) => (
                <tr key={i} className="border-b border-gray-800">
                  <td className="py-2">{i + 1}</td>
                  <td className="py-2">{d.class_name}</td>
                  <td className="py-2">{(d.confidence * 100).toFixed(1)}%</td>
                  <td className="py-2 font-mono text-xs">
                    [{d.bbox.map(v => Math.round(v)).join(', ')}]
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="flex gap-3">
        <button onClick={downloadImage}
          className="py-2 px-6 bg-green-700 hover:bg-green-600 text-white rounded-lg text-sm transition"
        >
          Download annotated image
        </button>
        <button onClick={downloadJson}
          className="py-2 px-6 bg-gray-700 hover:bg-gray-600 text-white rounded-lg text-sm transition"
        >
          Download detections (JSON)
        </button>
      </div>
    </div>
  )
}
