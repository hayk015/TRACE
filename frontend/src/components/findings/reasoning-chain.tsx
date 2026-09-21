"use client"

import { CheckCircle2, ChevronDown, Binary, Search, BrainCircuit, AlertTriangle } from "lucide-react"

const steps = [
  {
    id: 1,
    title: "Document Retrieval",
    description: "Extracted sections related to 'data location' from MSA and EU Addendum.",
    icon: Search,
    status: "SUCCESS"
  },
  {
    id: 2,
    title: "Semantic Analysis",
    description: "Identified geographic processing requirements in both documents.",
    icon: BrainCircuit,
    status: "SUCCESS"
  },
  {
    id: 3,
    title: "Logical Comparison",
    description: "Evaluated rule intersection between 'US processing allowed' (MSA) and 'EU exclusively' (Addendum).",
    icon: Binary,
    status: "SUCCESS"
  },
  {
    id: 4,
    title: "Conflict Detection",
    description: "Confirmed mutual exclusivity of geographic constraints.",
    icon: AlertTriangle,
    status: "SUCCESS"
  }
]

export function ReasoningChain() {
  return (
    <div className="p-6">
      <div className="relative space-y-8 before:absolute before:inset-0 before:ml-5 before:-translate-x-px md:before:mx-auto md:before:translate-x-0 before:h-full before:w-0.5 before:bg-gradient-to-b before:from-transparent before:via-border before:to-transparent">
        {steps.map((step, index) => (
          <div key={step.id} className="relative flex items-center justify-between md:justify-normal md:odd:flex-row-reverse group is-active">
            {/* Icon */}
            <div className="flex items-center justify-center w-10 h-10 rounded-full border-4 border-background bg-primary/10 text-primary shadow shrink-0 md:order-1 md:group-odd:-translate-x-1/2 md:group-even:translate-x-1/2 z-10">
              <step.icon className="w-4 h-4" />
            </div>
            
            {/* Card */}
            <div className="w-[calc(100%-4rem)] md:w-[calc(50%-2.5rem)] p-4 rounded-lg border bg-card shadow-sm">
              <div className="flex items-center justify-between mb-1">
                <span className="font-semibold text-sm text-foreground">Step {step.id}: {step.title}</span>
                <CheckCircle2 className="w-4 h-4 text-green-500" />
              </div>
              <p className="text-xs text-muted-foreground">{step.description}</p>
              
              <div className="mt-3 pt-3 border-t flex items-center text-xs text-primary cursor-pointer hover:underline">
                View Data
                <ChevronDown className="w-3 h-3 ml-1" />
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}
