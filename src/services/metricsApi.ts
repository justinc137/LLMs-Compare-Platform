export interface RegisteredMetric {
  name: string;
  description: string;
  category: 'builtin' | 'custom' | 'composite' | string;
  tags: string[];
  threshold: number | null;
  is_builtin: boolean;
  code?: string;
  created_at?: string;
  updated_at?: string;
}

export interface ValidationResponse {
  ok: boolean;
  valid?: boolean;
  errors?: string[];
  warnings?: string[];
  functions?: string[];
  classes?: string[];
  decorated_metrics?: string[];
  node_count?: number;
  error?: string;
}

export interface SampleInput {
  id?: string | number;
  output: string;
  reference: string;
  context?: Record<string, unknown>;
}

export interface MetricSampleResult {
  metric: string;
  score: number;
  passed: boolean | null;
  details: Record<string, unknown>;
  error: string | null;
  latency_ms: number;
}

export interface MetricSummaryStats {
  mean: number;
  min: number;
  max: number;
  stdev: number;
  avg_latency_ms: number;
  pass_rate: number | null;
  error_count: number;
  sample_count: number;
  threshold: number | null;
  category: string;
}

export interface ExecutionReport {
  ok: boolean;
  summary: Record<string, MetricSummaryStats>;
  samples: Array<{
    id: string | number;
    output: string;
    reference: string;
    scores: Record<string, MetricSampleResult>;
  }>;
  missing_metrics: string[];
  total_latency_ms: number;
  compile_stdout: string;
  error?: string;
}

export async function fetchRegisteredMetrics(): Promise<RegisteredMetric[]> {
  const res = await fetch('/api/metrics');
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to load metrics from Python engine.');
  }
  return data.metrics || [];
}

export async function validateMetricCode(code: string): Promise<ValidationResponse> {
  const res = await fetch('/api/metrics/validate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ code }),
  });
  return res.json();
}

export async function registerMetric(payload: {
  name: string;
  code: string;
  description: string;
  tags: string[];
  threshold: number | null;
}): Promise<{ metric: RegisteredMetric; metrics: RegisteredMetric[] }> {
  const res = await fetch('/api/metrics/register', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to register metric.');
  }
  return { metric: data.metric, metrics: data.metrics };
}

export async function unregisterMetric(name: string): Promise<RegisteredMetric[]> {
  const res = await fetch(`/api/metrics/${encodeURIComponent(name)}`, {
    method: 'DELETE',
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to remove metric.');
  }
  return data.metrics || [];
}

export async function executeMetrics(payload: {
  samples: SampleInput[];
  metrics?: string[];
  inline_metric?: {
    name?: string;
    code: string;
    description?: string;
    tags?: string[];
    threshold?: number | null;
  };
}): Promise<ExecutionReport> {
  const res = await fetch('/api/metrics/execute', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to execute Python metrics.');
  }
  return data;
}
