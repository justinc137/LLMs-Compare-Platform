export interface HFDatasetSummary {
  id: string;
  author?: string;
  description: string;
  downloads: number;
  likes: number;
  tags: string[];
  gated?: boolean;
  last_modified?: string;
  config?: string;
  split?: string;
  num_rows?: number;
  saved_at?: string;
}

export interface HFSplitOption {
  dataset: string;
  config: string;
  split: string;
}

export interface HFNormalizedRow {
  row_idx: number;
  data: Record<string, string>;
}

export interface HFRowsResponse {
  dataset: string;
  config: string;
  split: string;
  offset: number;
  length: number;
  num_rows_total: number;
  features: string[];
  rows: HFNormalizedRow[];
  suggested_prompt_col: string;
  suggested_ref_col: string;
}

export async function fetchSavedDatasets(): Promise<HFDatasetSummary[]> {
  const res = await fetch('/api/datasets/saved');
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to load saved datasets.');
  }
  return data.datasets || [];
}

export async function saveDataset(dataset: HFDatasetSummary): Promise<HFDatasetSummary[]> {
  const res = await fetch('/api/datasets/saved', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ dataset }),
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to save dataset.');
  }
  return data.datasets || [];
}

export async function removeSavedDataset(id: string): Promise<HFDatasetSummary[]> {
  const res = await fetch(`/api/datasets/saved?id=${encodeURIComponent(id)}`, {
    method: 'DELETE',
  });
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to remove dataset.');
  }
  return data.datasets || [];
}

export async function searchHFDatasets(query: string, limit = 12): Promise<HFDatasetSummary[]> {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  const res = await fetch(`/api/datasets/search?${params.toString()}`);
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to search Hugging Face datasets.');
  }
  return data.datasets || [];
}

export async function fetchHFSplits(datasetId: string): Promise<HFSplitOption[]> {
  const params = new URLSearchParams({ dataset: datasetId });
  const res = await fetch(`/api/datasets/splits?${params.toString()}`);
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to load dataset splits.');
  }
  return data.splits || [];
}

export async function fetchHFRows(
  datasetId: string,
  config: string,
  split: string,
  offset = 0,
  length = 10
): Promise<HFRowsResponse> {
  const params = new URLSearchParams({
    dataset: datasetId,
    config,
    split,
    offset: String(offset),
    length: String(length),
  });
  const res = await fetch(`/api/datasets/rows?${params.toString()}`);
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || 'Failed to fetch dataset rows.');
  }
  return data;
}
