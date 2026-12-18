export type BuiltinMetric = 'accuracy' | 'relevance' | 'fluency' | 'bleu' | 'rouge' | 'rouge1' | 'rouge2' | 'rougeL' | 'meteor' | 'bertscore' | 'custom';
export type Metric = BuiltinMetric | (string & {});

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
