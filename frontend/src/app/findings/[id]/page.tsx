import { TraceWorkspaceFrame } from "@/components/trace-workspace-frame"

export default async function FindingDetailPage({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params
  return <TraceWorkspaceFrame view="findings" findingId={id} />
}
