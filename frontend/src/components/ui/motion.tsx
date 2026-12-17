'use client'

import { useCallback, useEffect, useLayoutEffect, useRef, useState, type PointerEvent } from 'react'

function prefersReducedMotion() {
  return typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches
}

/** Counts from the previous value to the next one. Screen readers only get the final value. */
export function CountUp({ value, duration = 850 }: { value: number; duration?: number }) {
  const [shown, setShown] = useState(0)
  const from = useRef(0)

  useEffect(() => {
    if (prefersReducedMotion()) {
      from.current = value
      setShown(value)
      return
    }
    const start = from.current
    let frame = 0
    let startTime: number | null = null
    const tick = (time: number) => {
      startTime ??= time
      const progress = Math.min(1, (time - startTime) / duration)
      const next = Math.round(start + (value - start) * (1 - Math.pow(1 - progress, 4)))
      from.current = next
      setShown(next)
      if (progress < 1) frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [duration, value])

  return (
    <>
      <span aria-hidden="true">{shown}</span>
      <span className="sr-only">{value}</span>
    </>
  )
}

/** Feeds pointer position to the .spotlight effect. */
export function trackPointer(event: PointerEvent<HTMLElement>) {
  const box = event.currentTarget.getBoundingClientRect()
  event.currentTarget.style.setProperty('--mx', `${event.clientX - box.left}px`)
  event.currentTarget.style.setProperty('--my', `${event.clientY - box.top}px`)
}

/**
 * Measures the child marked data-active="true" so a highlight can slide to it.
 * `signature` should change whenever the active item or the labels change.
 */
export function useSlidingIndicator<T extends HTMLElement>(signature: string) {
  const ref = useRef<T>(null)
  const [box, setBox] = useState<{ left: number; top: number; width: number; height: number } | null>(null)

  const measure = useCallback(() => {
    const active = ref.current?.querySelector<HTMLElement>('[data-active="true"]')
    setBox(active ? { left: active.offsetLeft, top: active.offsetTop, width: active.offsetWidth, height: active.offsetHeight } : null)
  }, [])

  useLayoutEffect(() => {
    measure()
    const container = ref.current
    if (!container) return
    const observer = new ResizeObserver(measure)
    observer.observe(container)
    // Web fonts change label widths after first paint.
    void document.fonts?.ready.then(measure)
    return () => observer.disconnect()
  }, [measure, signature])

  return { ref, box }
}
