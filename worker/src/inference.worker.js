import { env, pipeline } from '@huggingface/transformers';

let activePipeline = null;
let activeModelKey = null;
let activeSpec = null;
let activeBackend = 'wasm';
let loadingModelKey = null;
let loadingPromise = null;

async function detectBackend() {
  if (typeof navigator !== 'undefined' && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        return 'webgpu';
      }
    } catch {
      // Fall back to WASM when WebGPU adapter probe fails
    }
  }
  return 'wasm';
}

function buildGenerativePrompt(text, spec) {
  const labels = (spec.labels || []).join(', ');
  if (spec.prompt_template) {
    return spec.prompt_template
      .replaceAll('{text}', text)
      .replaceAll('{labels}', labels);
  }
  if (labels) {
    return `Classify the following text into exactly one of these labels: [${labels}]. Reply with ONLY the label name.\n\nText: ${text}\nLabel:`;
  }
  return `Classify the following text concisely with a single label.\n\nText: ${text}\nLabel:`;
}

function extractGeneratedLabel(generatedText, labels) {
  const cleaned = String(generatedText || '').trim();
  if (Array.isArray(labels) && labels.length > 0) {
    const lower = cleaned.toLowerCase();
    for (const candidate of labels) {
      if (lower === candidate.toLowerCase()) {
        return candidate;
      }
    }
    for (const candidate of labels) {
      if (lower.includes(candidate.toLowerCase())) {
        return candidate;
      }
    }
  }
  const firstLine = cleaned.split(/\r?\n/)[0] || '';
  return firstLine.replace(/^["'`]+|["'`.,:;]+$/g, '').trim();
}

async function loadModel(spec, origin) {
  const preferredBackend = await detectBackend();
  const modelKey = `${spec.source}:${spec.model_id}:${spec.task}:${spec.dtype}`;
  if (activePipeline && activeModelKey === modelKey) {
    self.postMessage({
      type: 'model_status',
      status: 'ready',
      pct: 100,
      modelId: spec.model_id,
      backend: activeBackend,
      message: `Model already loaded (${activeBackend})`,
    });
    return;
  }

  if (loadingPromise && loadingModelKey === modelKey) {
    return loadingPromise;
  }
  loadingModelKey = modelKey;
  loadingPromise = _loadModelImpl(spec, origin, modelKey, preferredBackend).finally(() => {
    if (loadingModelKey === modelKey) {
      loadingModelKey = null;
      loadingPromise = null;
    }
  });
  return loadingPromise;
}

async function _loadModelImpl(spec, origin, modelKey, preferredBackend) {

  // Configure Transformers.js v3 local LAN hosting vs Hugging Face Hub
  if (spec.source === 'lan') {
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = `${origin}/models/`;
  } else {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
  }

  // Point ONNX Runtime WASM files to our locally served /worker/ort/ path for offline LAN support
  if (env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.wasmPaths = `${origin}/worker/ort/`;
    if (!self.crossOriginIsolated) {
      env.backends.onnx.wasm.numThreads = 1;
    }
  }

  const backendsToTry = preferredBackend === 'webgpu' ? ['webgpu', 'wasm'] : ['wasm'];
  let lastError = null;

  for (const device of backendsToTry) {
    try {
      self.postMessage({
        type: 'model_status',
        status: 'loading',
        pct: 5,
        modelId: spec.model_id,
        backend: device,
        message: `Initializing ${spec.model_id} on ${device.toUpperCase()}...`,
      });

      const progressCallback = (info) => {
        let pct = 10;
        if (typeof info?.progress === 'number' && Number.isFinite(info.progress)) {
          pct = Math.max(5, Math.min(99, info.progress));
        } else if (info?.status === 'done' || info?.status === 'ready') {
          pct = 99;
        }
        self.postMessage({
          type: 'model_status',
          status: 'downloading',
          pct,
          modelId: spec.model_id,
          backend: device,
          message: info?.file ? `${info.status || 'loading'}: ${info.file}` : (info?.status || 'Loading model...'),
        });
      };

      const opts = {
        device,
        progress_callback: progressCallback,
      };
      if (spec.dtype) {
        opts.dtype = spec.dtype;
      }

      activePipeline = await pipeline(spec.task || 'text-classification', spec.model_id, opts);
      activeModelKey = modelKey;
      activeSpec = spec;
      activeBackend = device;

      self.postMessage({
        type: 'model_status',
        status: 'ready',
        pct: 100,
        modelId: spec.model_id,
        backend: device,
        message: `Ready on ${device.toUpperCase()}`,
      });
      return;
    } catch (err) {
      lastError = err;
      activePipeline = null;
      activeModelKey = null;
    }
  }

  self.postMessage({
    type: 'model_status',
    status: 'error',
    pct: 0,
    modelId: spec.model_id,
    backend: 'wasm',
    message: lastError ? String(lastError.message || lastError) : 'Failed to load model',
  });
}

async function inferItem(item, spec) {
  const t0 = performance.now();
  const task = spec.task || 'text-classification';

  if (task === 'zero-shot-classification') {
    const labels = spec.labels?.length ? spec.labels : ['positive', 'negative', 'neutral'];
    const out = await activePipeline(item.text, labels);
    const topLabel = out?.labels?.[0] ?? '';
    const topScore = typeof out?.scores?.[0] === 'number' ? out.scores[0] : null;
    return {
      itemId: item.id,
      label: topLabel,
      confidence: topScore,
      raw: out,
      latencyMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  }

  if (task === 'text-generation') {
    const prompt = buildGenerativePrompt(item.text, spec);
    const out = await activePipeline(prompt, {
      max_new_tokens: spec.max_new_tokens || 16,
      do_sample: false,
      return_full_text: false,
    });
    const rawText = Array.isArray(out) ? out[0]?.generated_text : out?.generated_text;
    return {
      itemId: item.id,
      label: extractGeneratedLabel(rawText, spec.labels),
      confidence: null,
      raw: rawText,
      latencyMs: Math.round((performance.now() - t0) * 100) / 100,
    };
  }

  // Default: text-classification
  const out = await activePipeline(item.text);
  const top = Array.isArray(out) ? out[0] : out;
  return {
    itemId: item.id,
    label: String(top?.label ?? ''),
    confidence: typeof top?.score === 'number' ? Math.round(top.score * 10000) / 10000 : null,
    raw: out,
    latencyMs: Math.round((performance.now() - t0) * 100) / 100,
  };
}

async function runChunk(payload) {
  const { jobId, chunkId, attemptId, items } = payload;
  if (!activePipeline || !activeSpec) {
    self.postMessage({
      type: 'chunk_error',
      jobId,
      chunkId,
      attemptId,
      error: 'Model not loaded in worker',
    });
    return;
  }

  const chunkStart = performance.now();
  const predictions = [];
  try {
    for (let i = 0; i < items.length; i++) {
      const pred = await inferItem(items[i], activeSpec);
      predictions.push(pred);
      self.postMessage({
        type: 'chunk_progress',
        jobId,
        chunkId,
        attemptId,
        completedInChunk: i + 1,
        totalInChunk: items.length,
      });
    }
    self.postMessage({
      type: 'chunk_result',
      jobId,
      chunkId,
      attemptId,
      predictions,
      durationMs: Math.round((performance.now() - chunkStart) * 100) / 100,
    });
  } catch (err) {
    self.postMessage({
      type: 'chunk_error',
      jobId,
      chunkId,
      attemptId,
      error: err ? String(err.message || err) : 'Inference failure',
    });
  }
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (msg.type === 'probe') {
    const backend = await detectBackend();
    self.postMessage({ type: 'probed', backend });
  } else if (msg.type === 'load_model') {
    await loadModel(msg.model, msg.origin);
  } else if (msg.type === 'run_chunk') {
    await runChunk(msg);
  }
};
