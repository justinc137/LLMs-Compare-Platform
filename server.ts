import express from 'express';
import { spawn } from 'node:child_process';
import path from 'node:path';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const RUNNER_PATH = path.resolve(__dirname, 'eval_core', 'runner.py');
const PYTHON_TIMEOUT_MS = 5000;
const MAX_OUTPUT_BYTES = 2 * 1024 * 1024;
const METRIC_NAME_RE = /^[a-z][a-z0-9_]{1,47}$/;

if (!RUNNER_PATH.startsWith(path.resolve(__dirname) + path.sep)) {
  throw new Error('Resolved Python runner path escapes workspace directory.');
}

interface PythonResponse {
  ok: boolean;
  error?: string;
  [key: string]: unknown;
}

function invokePythonEngine(
  payload: Record<string, unknown>,
  options?: { allowHfToken?: boolean; timeoutMs?: number }
): Promise<PythonResponse> {
  const timeoutMs = options?.timeoutMs ?? PYTHON_TIMEOUT_MS;
  const env: NodeJS.ProcessEnv = {
    PATH: process.env.PATH || '/usr/bin:/bin',
    PYTHONDONTWRITEBYTECODE: '1',
  };
  if (options?.allowHfToken && process.env.HF_TOKEN) {
    env.HF_TOKEN = process.env.HF_TOKEN;
  }

  return new Promise((resolve, reject) => {
    const child = spawn('python3', ['-I', RUNNER_PATH], {
      cwd: __dirname,
      shell: false,
      stdio: ['pipe', 'pipe', 'pipe'],
      env,
    });

    let stdout = '';
    let stderr = '';
    let settled = false;

    const timer = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill('SIGKILL');
        reject(new Error(`Python engine timed out after ${Math.round(timeoutMs / 1000)} seconds.`));
      }
    }, timeoutMs);

    child.stdout.on('data', (chunk: Buffer) => {
      if (stdout.length + chunk.length > MAX_OUTPUT_BYTES) {
        if (!settled) {
          settled = true;
          clearTimeout(timer);
          child.kill('SIGKILL');
          reject(new Error('Python metrics engine output exceeded maximum allowed size.'));
        }
        return;
      }
      stdout += chunk.toString('utf8');
    });

    child.stderr.on('data', (chunk: Buffer) => {
      if (stderr.length < 4096) {
        stderr += chunk.toString('utf8');
      }
    });

    child.on('error', (err) => {
      if (!settled) {
        settled = true;
        clearTimeout(timer);
        reject(new Error(`Failed to launch Python engine: ${err.message}`));
      }
    });

    child.on('close', () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      const trimmed = stdout.trim();
      if (!trimmed) {
        reject(new Error(stderr.trim() || 'Python metrics engine returned an empty response.'));
        return;
      }
      try {
        const parsed = JSON.parse(trimmed) as PythonResponse;
        resolve(parsed);
      } catch {
        reject(new Error('Python metrics engine returned invalid JSON.'));
      }
    });

    child.stdin.write(JSON.stringify(payload), 'utf8');
    child.stdin.end();
  });
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '256kb' }));

  // List built-in and registered custom metrics
  app.get('/api/metrics', async (_req, res) => {
    try {
      const result = await invokePythonEngine({ action: 'list' });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  // Validate syntax & AST safety of custom Python scoring function
  app.post('/api/metrics/validate', async (req, res) => {
    const code = typeof req.body?.code === 'string' ? req.body.code : '';
    if (!code.trim()) {
      res.status(400).json({ ok: false, error: 'Code is required.' });
      return;
    }
    try {
      const result = await invokePythonEngine({ action: 'validate', code });
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  // Register or update a custom Python scoring function
  app.post('/api/metrics/register', async (req, res) => {
    const name = typeof req.body?.name === 'string' ? req.body.name.trim() : '';
    const code = typeof req.body?.code === 'string' ? req.body.code : '';
    const description = typeof req.body?.description === 'string' ? req.body.description : '';
    const tags = Array.isArray(req.body?.tags) ? req.body.tags : [];
    const threshold = req.body?.threshold;

    if (!METRIC_NAME_RE.test(name)) {
      res.status(400).json({
        ok: false,
        error: 'Metric name must start with a lowercase letter and use only lowercase letters, numbers, or underscores (2-48 chars).',
      });
      return;
    }
    if (!code.trim()) {
      res.status(400).json({ ok: false, error: 'Metric Python code cannot be empty.' });
      return;
    }

    try {
      const result = await invokePythonEngine({
        action: 'register',
        name,
        code,
        description,
        tags,
        threshold,
      });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.status(201).json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  // Execute registered or inline Python metrics on single/batch samples
  app.post('/api/metrics/execute', async (req, res) => {
    const samples = Array.isArray(req.body?.samples) ? req.body.samples : [];
    const metrics = Array.isArray(req.body?.metrics) ? req.body.metrics : undefined;
    const inlineMetric = req.body?.inline_metric && typeof req.body.inline_metric === 'object'
      ? req.body.inline_metric
      : undefined;

    if (samples.length === 0 || samples.length > 100) {
      res.status(400).json({ ok: false, error: 'Provide between 1 and 100 samples.' });
      return;
    }

    const sanitizedSamples = samples.map((s: Record<string, unknown>, idx: number) => ({
      id: typeof s?.id === 'string' || typeof s?.id === 'number' ? s.id : idx + 1,
      output: typeof s?.output === 'string' ? s.output.slice(0, 10000) : '',
      reference: typeof s?.reference === 'string' ? s.reference.slice(0, 10000) : '',
      context: s?.context && typeof s.context === 'object' && !Array.isArray(s.context) ? s.context : undefined,
    }));

    try {
      const result = await invokePythonEngine({
        action: 'execute',
        samples: sanitizedSamples,
        metrics,
        inline_metric: inlineMetric,
      });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  // Unregister a custom metric
  app.delete('/api/metrics/:name', async (req, res) => {
    const name = req.params.name;
    if (!METRIC_NAME_RE.test(name)) {
      res.status(400).json({ ok: false, error: 'Invalid metric name.' });
      return;
    }
    try {
      const result = await invokePythonEngine({ action: 'unregister', name });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  // --- Live Hugging Face Datasets Endpoints ---
  const DATASET_ID_RE = /^[A-Za-z0-9_.-]{1,64}(?:\/[A-Za-z0-9_.-]{1,64})?$/;

  app.get('/api/datasets/saved', async (_req, res) => {
    try {
      const result = await invokePythonEngine({ action: 'datasets_list_saved' });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  app.post('/api/datasets/saved', async (req, res) => {
    const dataset = req.body?.dataset;
    const id = typeof dataset?.id === 'string' ? dataset.id.trim() : '';
    if (!DATASET_ID_RE.test(id)) {
      res.status(400).json({ ok: false, error: 'Invalid Hugging Face dataset ID.' });
      return;
    }
    try {
      const result = await invokePythonEngine({ action: 'datasets_save', dataset });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.status(201).json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  app.delete('/api/datasets/saved', async (req, res) => {
    const id = typeof req.query.id === 'string' ? req.query.id.trim() : '';
    if (!DATASET_ID_RE.test(id)) {
      res.status(400).json({ ok: false, error: 'Invalid dataset ID.' });
      return;
    }
    try {
      const result = await invokePythonEngine({ action: 'datasets_remove', id });
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  app.get('/api/datasets/search', async (req, res) => {
    const query = typeof req.query.q === 'string' ? req.query.q.slice(0, 100) : '';
    const limit = Math.max(1, Math.min(30, Number(req.query.limit) || 12));
    try {
      const result = await invokePythonEngine(
        { action: 'datasets_search', query, limit },
        { allowHfToken: true, timeoutMs: 12000 }
      );
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  app.get('/api/datasets/splits', async (req, res) => {
    const dataset = typeof req.query.dataset === 'string' ? req.query.dataset.trim() : '';
    if (!DATASET_ID_RE.test(dataset)) {
      res.status(400).json({ ok: false, error: 'Invalid Hugging Face dataset ID.' });
      return;
    }
    try {
      const result = await invokePythonEngine(
        { action: 'datasets_splits', dataset },
        { allowHfToken: true, timeoutMs: 12000 }
      );
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  app.get('/api/datasets/rows', async (req, res) => {
    const dataset = typeof req.query.dataset === 'string' ? req.query.dataset.trim() : '';
    const config = typeof req.query.config === 'string' ? req.query.config.trim() : '';
    const split = typeof req.query.split === 'string' ? req.query.split.trim() : '';
    const offset = Math.max(0, Math.min(100000, Number(req.query.offset) || 0));
    const length = Math.max(1, Math.min(25, Number(req.query.length) || 10));

    if (!DATASET_ID_RE.test(dataset) || !config || !split) {
      res.status(400).json({ ok: false, error: 'Valid dataset, config, and split are required.' });
      return;
    }
    try {
      const result = await invokePythonEngine(
        { action: 'datasets_rows', dataset, config, split, offset, length },
        { allowHfToken: true, timeoutMs: 12000 }
      );
      if (!result.ok) {
        res.status(400).json(result);
        return;
      }
      res.json(result);
    } catch (err) {
      res.status(500).json({ ok: false, error: err instanceof Error ? err.message : 'Internal server error' });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      const indexFile = path.join(distDir, 'index.html');
      if (fs.existsSync(indexFile)) {
        res.sendFile(indexFile);
      } else {
        res.status(404).send('Build output not found.');
      }
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`EVAL-CORE server listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
