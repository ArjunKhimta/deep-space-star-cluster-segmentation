import { useState, useRef } from 'react'
import { useNavigate } from 'react-router-dom'
import { predictImage } from '../api/client'

export default function UploadPage() {
  const [file,      setFile]      = useState(null)
  const [preview,   setPreview]   = useState(null)
  const [loading,   setLoading]   = useState(false)
  const [error,     setError]     = useState(null)
  const [dragging,  setDragging]  = useState(false)
  const [conf,      setConf]      = useState(0.25)
  const inputRef  = useRef()
  const navigate  = useNavigate()

  function handleFile(f) {
    if (!f || !f.type.startsWith('image/')) return
    setFile(f)
    setPreview(URL.createObjectURL(f))
    setError(null)
  }

  async function handlePredict() {
    if (!file) return
    setLoading(true)
    setError(null)
    try {
      const result = await predictImage(file, { conf })
      navigate('/results', {
        state: {
          originalUrl:  preview,
          annotatedUrl: result.imageUrl,
          detections:   result.detections,
          filename:     file.name,
          conf
        }
      })
    } catch (e) {
      setError('Prediction failed. Is the backend running?')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold text-white">Upload Astronomical Image</h1>

      {/* Drop zone */}
      <div
        onClick={() => inputRef.current.click()}
        onDragOver={e => { e.preventDefault(); setDragging(true) }}
        onDragLeave={() => setDragging(false)}
        onDrop={e => { e.preventDefault(); setDragging(false); handleFile(e.dataTransfer.files[0]) }}
        className={`border-2 border-dashed rounded-xl p-12 text-center cursor-pointer transition
          ${dragging ? 'border-indigo-400 bg-indigo-950' : 'border-gray-700 hover:border-gray-500'}`}
      >
        <input
          ref={inputRef} type="file" accept="image/*" className="hidden"
          onChange={e => handleFile(e.target.files[0])}
        />
        {preview
          ? <img src={preview} className="max-h-64 mx-auto rounded" alt="preview" />
          : <p className="text-gray-400">Drag an image here or click to browse</p>
        }
      </div>

      {/* Confidence threshold slider */}
      <div className="bg-gray-900 border border-gray-800 rounded-lg p-4 space-y-2">
        <div className="flex items-center justify-between">
          <label className="text-sm text-gray-300">Confidence threshold</label>
          <span className="text-sm font-mono text-indigo-400">{conf.toFixed(2)}</span>
        </div>
        <input
          type="range" min="0.05" max="0.95" step="0.05"
          value={conf} onChange={e => setConf(parseFloat(e.target.value))}
          className="w-full accent-indigo-500"
        />
        <p className="text-xs text-gray-500">
          Lower = more detections (incl. faint clusters), higher = fewer but more confident.
        </p>
      </div>

      {error && <p className="text-red-400 text-sm">{error}</p>}

      <button
        onClick={handlePredict}
        disabled={!file || loading}
        className="w-full py-3 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40
                   disabled:cursor-not-allowed text-white rounded-lg font-medium transition"
      >
        {loading ? 'Running detection...' : 'Run prediction'}
      </button>
    </div>
  )
}
