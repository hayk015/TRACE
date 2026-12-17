/** Re-mounts on each navigation, so every page eases in. Opacity only: no transform, so overlays stay viewport-fixed. */
export default function PageTransition({ children }: { children: React.ReactNode }) {
  return <div className="animate-fade">{children}</div>
}
