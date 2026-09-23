'use client'

import { useEffect, useState } from 'react'
import { FileText, Download, Clock, ShieldAlert, ArrowRight } from 'lucide-react'
import { subscribeToPolicyReports, type PolicyReport } from '@/lib/firebase'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'

export default function ReportsPage() {
  const [reports, setReports] = useState<PolicyReport[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    const unsubscribe = subscribeToPolicyReports((data) => {
      setReports(data)
      setLoading(false)
    })
    return () => unsubscribe()
  }, [])

  const handleDownload = (report: PolicyReport) => {
    if (report.file_url) {
      window.open(report.file_url, '_blank')
    } else {
      // Fallback for generated reports without a direct file_url uploaded
      const blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' })
      const url = URL.createObjectURL(blob)
      const a = document.createElement('a')
      a.href = url
      a.download = `${report.report_id}.json`
      a.click()
    }
  }

  if (loading) {
    return (
      <div className="flex h-[50vh] items-center justify-center">
        <div className="flex flex-col items-center gap-4 text-muted-foreground">
          <div className="h-8 w-8 animate-spin rounded-full border-4 border-primary border-t-transparent" />
          <p>Loading generated reports...</p>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Compliance Reports</h1>
        <p className="text-muted-foreground">
          View and download generated risk dossiers, policy matching results, and compliance audits.
        </p>
      </div>

      {reports.length === 0 ? (
        <Card className="border-dashed">
          <CardContent className="flex flex-col items-center justify-center py-12 text-center">
            <div className="rounded-full bg-primary/10 p-4 mb-4">
              <FileText className="h-8 w-8 text-primary" />
            </div>
            <h3 className="text-lg font-semibold">No reports generated yet</h3>
            <p className="text-sm text-muted-foreground max-w-sm mt-1">
              Navigate to the Risk Intelligence workspace to generate and export your first Executive Risk Dossier.
            </p>
          </CardContent>
        </Card>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
          {reports.map((report) => (
            <Card key={report.id} className="flex flex-col">
              <CardHeader className="pb-3">
                <div className="flex items-start justify-between">
                  <Badge variant={report.priority === 'CRITICAL' ? 'destructive' : 'default'} className="mb-2">
                    {report.priority}
                  </Badge>
                  <span className="text-xs text-muted-foreground flex items-center gap-1">
                    <Clock className="h-3 w-3" />
                    {report.created_at?.toDate ? report.created_at.toDate().toLocaleDateString() : 'Just now'}
                  </span>
                </div>
                <CardTitle className="line-clamp-2 text-lg leading-tight">{report.title}</CardTitle>
                <CardDescription className="line-clamp-2 mt-1.5">{report.description}</CardDescription>
              </CardHeader>
              <CardContent className="mt-auto pt-4 flex flex-col gap-4">
                <div className="grid grid-cols-2 gap-4 rounded-lg bg-muted/50 p-3">
                  <div>
                    <p className="text-xs text-muted-foreground mb-1">Risk Score</p>
                    <p className="text-lg font-semibold flex items-center gap-1">
                      {report.risk_score}
                      <span className="text-xs text-muted-foreground font-normal">/100</span>
                    </p>
                  </div>
                  <div>
                    <p className="text-xs text-muted-foreground mb-1">Confidence</p>
                    <p className="text-lg font-semibold flex items-center gap-1">
                      {Math.round(report.conflict_confidence * (report.conflict_confidence <= 1 ? 100 : 1))}%
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <Button variant="outline" className="flex-1 gap-2" onClick={() => handleDownload(report)}>
                    <Download className="h-4 w-4" />
                    Download
                  </Button>
                  <Button variant="secondary" className="px-3" title="View details">
                    <ArrowRight className="h-4 w-4" />
                  </Button>
                </div>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  )
}
