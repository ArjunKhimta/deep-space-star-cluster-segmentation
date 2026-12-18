import { Link, useLocation } from 'react-router-dom'

export default function Navbar() {
  const { pathname } = useLocation()

  const link = (to, label) => (
    <Link
      to={to}
      className={`px-4 py-2 rounded text-sm transition
        ${pathname === to
          ? 'bg-indigo-600 text-white'
          : 'text-gray-300 hover:text-white'}`}
    >
      {label}
    </Link>
  )

  return (
    <nav className="border-b border-gray-800 px-6 py-3 flex items-center gap-6">
      <span className="text-white font-semibold tracking-wide">
        Star Cluster Segmentation
      </span>
      <div className="flex gap-2 ml-auto">
        {link('/',        'Upload')}
        {link('/metrics', 'Metrics')}
      </div>
    </nav>
  )
}