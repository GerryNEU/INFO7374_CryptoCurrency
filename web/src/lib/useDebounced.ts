import { useEffect, useState } from 'react'

/** The value, updated only after it has been stable for `ms` (contracts/ui.md: 250 ms). */
export function useDebounced<T>(value: T, ms = 250): T {
  const [debounced, setDebounced] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setDebounced(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return debounced
}
