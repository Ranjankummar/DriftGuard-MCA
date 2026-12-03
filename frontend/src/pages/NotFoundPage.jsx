import { Link } from 'react-router-dom'

export default function NotFoundPage() {
  return (
    <div className="mx-auto max-w-md py-20 text-center">
      <h1 className="text-xl font-semibold">Page not found</h1>
      <p className="mt-2 text-sm text-muted">This page does not exist or has not been built yet.</p>
      <Link to="/" className="mt-6 inline-block text-sm text-accent hover:underline">Back to dashboard</Link>
    </div>
  )
}
