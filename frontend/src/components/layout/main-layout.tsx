"use client"

import { Sidebar } from "./sidebar"
import { Header } from "./header"

export function MainLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex h-screen overflow-hidden bg-background">
      <div className="hidden lg:block">
        <Sidebar />
      </div>
      <div className="flex flex-col flex-1 overflow-hidden">
        <Header />
        <main className="page-gutter mx-auto w-full max-w-[var(--container-width)] flex-1 overflow-y-auto py-5 md:py-8">
          {children}
        </main>
      </div>
    </div>
  )
}
