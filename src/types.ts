export type Metric = 'accuracy' | 'relevance' | 'fluency' | 'bleu' | 'rouge' | 'meteor' | 'bertscore' | 'custom';

export interface Dataset {
  id: string;
  description: string;
  downloads: number;
}

export interface Experiment {
  id: string;
  name: string;
  dataset: string;
  models: string[];
  metrics: Metric[];
  status: 'running' | 'completed' | 'draft' | 'failed';
  createdAt?: string;
  results?: Record<string, Record<string, number>>;
}
