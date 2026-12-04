import { animate, useReducedMotion } from 'motion/react'
import { useEffect, useRef, useState } from 'react'

/**
 * Shows the server's text, counting up to it when a new result arrives (FR-026: off under reduced
 * motion). The animation only interpolates the digits of the text; the final frame is the exact
 * server text, so no figure is computed in the browser.
 */
export function CountUp({ text, value }: { text: string; value: number | null }) {
  const reduce = useReducedMotion()
  const [shown, setShown] = useState(text)
  const prev = useRef<string | null>(null)

  useEffect(() => {
    const first = prev.current === null
    prev.current = text
    const m = text.match(/^([^0-9-]*)(-?[\d,]*\.?\d+)(.*)$/)
    if (reduce || !m || value === null || !first) {
      setShown(text)
      return
    }
    const [, pre, digits, post] = m
    const target = Number(digits.replace(/,/g, ''))
    const decimals = (digits.split('.')[1] ?? '').length
    const grouped = digits.includes(',')
    const controls = animate(0, target, {
      duration: 0.6,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (v) => {
        const n = grouped ? v.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals }) : v.toFixed(decimals)
        setShown(`${pre}${n}${post}`)
      },
      onComplete: () => setShown(text),
    })
    return () => controls.stop()
  }, [text, value, reduce])

  return (
    <>
      <span aria-hidden>{shown}</span>
      <span className="sr-only">{text}</span>
    </>
  )
}
