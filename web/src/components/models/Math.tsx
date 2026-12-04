import katex from 'katex'
import 'katex/dist/katex.min.css'
import { useMemo } from 'react'
import { cn } from '@/lib/cn'

/** A LaTeX formula rendered by KaTeX (HTML for sight, MathML for screen readers). */
export function Math({ tex, display = true, className }: { tex: string; display?: boolean; className?: string }) {
  const html = useMemo(
    () => katex.renderToString(tex, { displayMode: display, throwOnError: false, output: 'htmlAndMathml', strict: 'ignore' }),
    [tex, display],
  )
  // eslint-disable-next-line react/no-danger -- KaTeX output of static, in-repo formulas
  return <span className={cn(display ? 'block overflow-x-auto py-1' : 'inline', className)} dangerouslySetInnerHTML={{ __html: html }} />
}
