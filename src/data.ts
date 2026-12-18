import { Experiment } from './types';

export const initialExperiments: Experiment[] = [
  {
    id: 'exp-004',
    name: 'Mistral vs Llama-3 vs Gemma (Latest)',
    dataset: 'HuggingFaceH4/instruction-dataset',
    models: ['Llama-3-8B-Instruct', 'Mistral-7B-Instruct-v0.2', 'Gemma-7B-It'],
    metrics: ['accuracy', 'relevance', 'fluency', 'bleu', 'rouge', 'meteor', 'bertscore', 'custom'],
    status: 'completed',
    createdAt: '2023-10-25',
    results: {
      'Llama-3-8B-Instruct': { accuracy: 0.85, relevance: 0.82, fluency: 0.90, bleu: 0.68, rouge: 0.74, meteor: 0.71, bertscore: 0.87, custom: 0.75 },
      'Mistral-7B-Instruct-v0.2': { accuracy: 0.88, relevance: 0.80, fluency: 0.85, bleu: 0.72, rouge: 0.77, meteor: 0.75, bertscore: 0.89, custom: 0.80 },
      'Gemma-7B-It': { accuracy: 0.84, relevance: 0.86, fluency: 0.88, bleu: 0.65, rouge: 0.71, meteor: 0.69, bertscore: 0.85, custom: 0.79 },
    },
  },
  {
    id: 'exp-003',
    name: 'Instruct Tuning Eval',
    dataset: 'squad_v2',
    models: ['Llama-3-8B', 'Mistral-7B'],
    metrics: ['accuracy', 'relevance'],
    status: 'completed',
    createdAt: '2023-10-20',
    results: {
      'Llama-3-8B': { accuracy: 0.82, relevance: 0.80 },
      'Mistral-7B': { accuracy: 0.84, relevance: 0.82 },
    },
  },
  {
    id: 'exp-001',
    name: 'Customer Support Bot A/B Test',
    dataset: 'HuggingFaceH4/instruction-dataset',
    models: ['Llama-3-8B-Instruct', 'Mistral-7B-Instruct-v0.2'],
    metrics: ['accuracy', 'relevance', 'fluency'],
    status: 'completed',
    createdAt: '2023-10-10',
    results: {
      'Llama-3-8B-Instruct': { accuracy: 0.75, relevance: 0.72, fluency: 0.80, custom: 0.65 },
      'Mistral-7B-Instruct-v0.2': { accuracy: 0.78, relevance: 0.75, fluency: 0.82, custom: 0.70 },
    },
  },
  {
    id: 'exp-002',
    name: 'Code Generation Quality',
    dataset: 'openai_humaneval',
    models: ['CodeLlama-13B', 'StarCoder2-15B'],
    metrics: ['accuracy', 'custom'],
    status: 'running',
    createdAt: '2023-10-26',
  },
  {
    id: 'exp-005',
    name: 'Toxicity Evaluation (Failed Run)',
    dataset: 'realtoxicityprompts',
    models: ['Llama-3-8B-Instruct', 'Mistral-7B-Instruct-v0.2'],
    metrics: ['custom'],
    status: 'failed',
    createdAt: '2023-10-27',
  },
];
