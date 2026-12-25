const statusBadge = document.getElementById('status-badge');
const workerMetaEl = document.getElementById('worker-meta');
const backendLabelEl = document.getElementById('backend-label');
const modelNameEl = document.getElementById('model-name');
const modelProgressEl = document.getElementById('model-progress');
const modelDetailEl = document.getElementById('model-detail');
const itemsDoneEl = document.getElementById('items-done');
const chunksDoneEl = document.getElementById('chunks-done');
const currentChunkEl = document.getElementById('current-chunk');
const wsStateEl = document.getElementById('ws-state');
const logEl = document.getElementById('log');
const togglePauseBtn = document.getElementById('toggle-pause-btn');
const wakeLockBtn = document.getElementById('wakelock-btn');
const reconnectBtn = document.getElementById('reconnect-btn');

function makeId(prefix) {
  const raw = typeof crypto !== 'undefined' && crypto.randomUUID
    ? crypto.randomUUID().replace(/-/g, '').slice(0, 12)
    : Math.random().toString(16).slice(2, 14);
  return `${prefix}_${raw}`;
}

// Persistent per-tab workerId (survives reload/reconnect); per-device token in localStorage
const workerId = sessionStorage.getItem('auzolan_worker_id') || (() => {
  const id = makeId('wrk');
  sessionStorage.setItem('auzolan_worker_id', id);
  return id;
})();

const sessionId = localStorage.getItem('auzolan_device_id') || (() => {
  const id = makeId('dev');
  localStorage.setItem('auzolan_device_id', id);
  return id;
})();

function getDeviceLabel() {
  const ua = navigator.userAgent || '';
  if (/Android/i.test(ua)) return 'Android';
  if (/iPhone|iPad/i.test(ua)) return 'iOS';
  if (/Windows/i.test(ua)) return 'Windows';
  if (/Mac OS X/i.test(ua)) return 'macOS';
  if (/Linux/i.test(ua)) return 'Linux';
  return 'Browser';
}

const inferenceWorker = new Worker(new URL('./inference.worker.js', import.meta.url), {
  type: 'module',
});

const workerToken = new URLSearchParams(location.search).get('token') || '';

let ws = null;
let hasProbed = false;
let detectedBackend = 'unknown';
let modelLoadedId = null;
let heartbeatIntervalMs = 2500;
let heartbeatTimer = null;
let retryWorkTimer = null;
let reconnectTimer = null;
let reconnectDelayMs = 1000;
let paused = false;
let wakeLock = null;

let itemsDone = 0;
let chunksDone = 0;
let activeAttempt = null; // { jobId, chunkId, attemptId, completedInChunk }

function appendLog(msg) {
  const ts = new Date().toLocaleTimeString();
  logEl.textContent = `[${ts}] ${msg}\n` + logEl.textContent.slice(0, 4000);
}

function setBadge(text, cls) {
  statusBadge.textContent = text;
  statusBadge.className = `badge ${cls || ''}`;
}

function sendWs(payload) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(payload));
    return true;
  }
  return false;
}

function startHeartbeat() {
  stopHeartbeat();
  heartbeatTimer = setInterval(() => {
    if (activeAttempt) {
      sendWs({
        type: 'heartbeat',
        attemptId: activeAttempt.attemptId,
        completedInChunk: activeAttempt.completedInChunk,
      });
    }
  }, heartbeatIntervalMs);
}

function stopHeartbeat() {
  if (heartbeatTimer) {
    clearInterval(heartbeatTimer);
    heartbeatTimer = null;
  }
}

function scheduleWorkPoll(delayMs = 1500) {
  if (retryWorkTimer) clearTimeout(retryWorkTimer);
  retryWorkTimer = setTimeout(() => {
    if (!paused && !activeAttempt && modelLoadedId) {
      sendWs({ type: 'request_work' });
    }
  }, delayMs);
}

inferenceWorker.onmessage = (event) => {
  const msg = event.data;

  if (msg.type === 'probed') {
    hasProbed = true;
    detectedBackend = msg.backend;
    backendLabelEl.textContent = `Backend: ${detectedBackend.toUpperCase()}`;
    workerMetaEl.textContent = `${workerId} · ${getDeviceLabel()} · ${detectedBackend.toUpperCase()}`;
    connectWebSocket();
    return;
  }

  if (msg.type === 'model_status') {
    backendLabelEl.textContent = `Backend: ${(msg.backend || detectedBackend).toUpperCase()}`;
    modelProgressEl.value = msg.pct || 0;
    modelDetailEl.textContent = msg.message || msg.status;

    if (msg.status === 'ready') {
      modelLoadedId = msg.modelId;
      setBadge('Ready', 'ready');
      appendLog(`Model ready: ${msg.modelId} (${msg.backend})`);
    } else if (msg.status === 'error') {
      modelLoadedId = null;
      setBadge('Model Error', 'error');
      appendLog(`Model error: ${msg.message}`);
    } else {
      setBadge('Loading Model', 'loading');
    }

    sendWs({
      type: 'model_progress',
      modelId: msg.modelId,
      status: msg.status,
      pct: msg.pct,
      message: msg.message,
    });
    return;
  }

  if (msg.type === 'chunk_progress') {
    if (activeAttempt && activeAttempt.attemptId === msg.attemptId) {
      activeAttempt.completedInChunk = msg.completedInChunk;
      currentChunkEl.textContent = `${msg.chunkId} (${msg.completedInChunk}/${msg.totalInChunk})`;
    }
    return;
  }

  if (msg.type === 'chunk_result') {
    const count = msg.predictions?.length || 0;
    appendLog(`Finished ${msg.chunkId} (${count} items in ${msg.durationMs}ms)`);
    sendWs({
      type: 'chunk_result',
      jobId: msg.jobId,
      chunkId: msg.chunkId,
      attemptId: msg.attemptId,
      predictions: msg.predictions,
      durationMs: msg.durationMs,
    });
    activeAttempt = null;
    stopHeartbeat();
    currentChunkEl.textContent = '—';
    setBadge(paused ? 'Paused' : 'Ready', paused ? 'loading' : 'ready');
    return;
  }

  if (msg.type === 'chunk_error') {
    appendLog(`Chunk error ${msg.chunkId}: ${msg.error}`);
    sendWs({
      type: 'chunk_error',
      jobId: msg.jobId,
      chunkId: msg.chunkId,
      attemptId: msg.attemptId,
      error: msg.error,
    });
    activeAttempt = null;
    stopHeartbeat();
    currentChunkEl.textContent = '—';
    setBadge('Ready', 'ready');
  }
};

function connectWebSocket() {
  if (reconnectTimer) {
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
  }
  if (ws) {
    const prev = ws;
    ws = null;
    prev.onopen = null;
    prev.onmessage = null;
    prev.onclose = null;
    prev.onerror = null;
    if (prev.readyState === WebSocket.OPEN || prev.readyState === WebSocket.CONNECTING) {
      prev.close();
    }
  }

  const wsProto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  const qs = workerToken ? `?token=${encodeURIComponent(workerToken)}` : '';
  const wsUrl = `${wsProto}//${location.host}/ws/worker${qs}`;
  wsStateEl.textContent = 'WS: connecting';
  const socket = new WebSocket(wsUrl);
  ws = socket;

  socket.onopen = () => {
    if (socket !== ws) return;
    reconnectDelayMs = 1000;
    wsStateEl.textContent = 'WS: connected';
    appendLog(`Connected to coordinator (${wsUrl})`);
    sendWs({
      type: 'register',
      workerId,
      sessionId,
      token: workerToken || undefined,
      modelLoadedId,
      activeAttemptId: activeAttempt?.attemptId || null,
      visibility: document.visibilityState || 'visible',
      capabilities: {
        backend: detectedBackend,
        deviceLabel: getDeviceLabel(),
        cores: navigator.hardwareConcurrency || null,
        memoryGB: navigator.deviceMemory || null,
      },
    });
  };

  socket.onmessage = (event) => {
    if (socket !== ws) return;
    const msg = JSON.parse(event.data);

    if (msg.type === 'registered') {
      heartbeatIntervalMs = msg.heartbeatIntervalMs || 2500;
      workerMetaEl.textContent = `${msg.displayName} (${workerId}) · ${getDeviceLabel()} · ${detectedBackend.toUpperCase()}`;
      if (!msg.model) {
        modelNameEl.textContent = 'Waiting for organizer to select a model...';
        setBadge('Connected', 'ready');
      } else {
        modelNameEl.textContent = `${msg.model.model_id} (${msg.model.task}, ${msg.model.source})`;
      }
      if (msg.resumeAttemptId && activeAttempt?.attemptId === msg.resumeAttemptId) {
        startHeartbeat();
      }
      return;
    }

    if (msg.type === 'load_model') {
      modelLoadedId = null;
      modelNameEl.textContent = `${msg.model.model_id} (${msg.model.task}, ${msg.model.source})`;
      appendLog(`Loading model: ${msg.model.model_id}`);
      inferenceWorker.postMessage({
        type: 'load_model',
        model: msg.model,
        origin: location.origin,
      });
      return;
    }

    if (msg.type === 'assign_chunk') {
      if (paused) {
        sendWs({
          type: 'chunk_error',
          jobId: msg.jobId,
          chunkId: msg.chunkId,
          attemptId: msg.attemptId,
          error: 'Worker paused by user',
        });
        return;
      }
      activeAttempt = {
        jobId: msg.jobId,
        chunkId: msg.chunkId,
        attemptId: msg.attemptId,
        completedInChunk: 0,
      };
      setBadge('Inferring', 'inferring');
      currentChunkEl.textContent = `${msg.chunkId} (0/${msg.items.length})`;
      appendLog(`Assigned ${msg.chunkId} (${msg.items.length} items, retry #${msg.retryCount})`);
      startHeartbeat();
      inferenceWorker.postMessage({
        type: 'run_chunk',
        jobId: msg.jobId,
        chunkId: msg.chunkId,
        attemptId: msg.attemptId,
        items: msg.items,
      });
      return;
    }

    if (msg.type === 'ack_result') {
      if (msg.accepted) {
        chunksDone += 1;
        chunksDoneEl.textContent = String(chunksDone);
        // Fetch live items count increment from logs or increment locally
        appendLog(`Accepted ${msg.chunkId} (${msg.attemptId})`);
      } else {
        appendLog(`Rejected ${msg.chunkId}: ${msg.reason}`);
      }
      return;
    }

    if (msg.type === 'cancel_attempt') {
      if (activeAttempt && activeAttempt.attemptId === msg.attemptId) {
        appendLog(`Cancelled ${msg.attemptId}: ${msg.reason || 'completed by peer'}`);
        activeAttempt = null;
        stopHeartbeat();
        currentChunkEl.textContent = '—';
        setBadge(paused ? 'Paused' : 'Ready', paused ? 'loading' : 'ready');
      }
      return;
    }

    if (msg.type === 'no_work') {
      scheduleWorkPoll(msg.retryAfterMs || 1500);
    }
  };

  socket.onclose = () => {
    if (socket !== ws) return;
    wsStateEl.textContent = 'WS: closed';
    stopHeartbeat();
    setBadge('Reconnecting', 'loading');
    appendLog(`Socket closed; retrying in ${reconnectDelayMs / 1000}s`);
    reconnectTimer = setTimeout(connectWebSocket, reconnectDelayMs);
    reconnectDelayMs = Math.min(5000, reconnectDelayMs * 1.5);
  };

  socket.onerror = () => {
    if (socket !== ws) return;
    wsStateEl.textContent = 'WS: error';
  };
}

// Track itemsDone cleanly when chunk_result fires
const origWorkerHandler = inferenceWorker.onmessage;
inferenceWorker.onmessage = (event) => {
  if (event.data?.type === 'chunk_result') {
    itemsDone += event.data.predictions?.length || 0;
    itemsDoneEl.textContent = String(itemsDone);
  }
  origWorkerHandler(event);
};

togglePauseBtn.addEventListener('click', () => {
  paused = !paused;
  togglePauseBtn.textContent = paused ? 'Resume Pulling Work' : 'Pause Pulling Work';
  if (!paused && modelLoadedId && !activeAttempt) {
    setBadge('Ready', 'ready');
    sendWs({ type: 'request_work' });
  } else if (paused && !activeAttempt) {
    setBadge('Paused', 'loading');
  }
});

wakeLockBtn.addEventListener('click', async () => {
  if (!('wakeLock' in navigator)) {
    appendLog('Screen Wake Lock API not supported in this browser');
    return;
  }
  try {
    if (wakeLock) {
      await wakeLock.release();
      wakeLock = null;
      wakeLockBtn.textContent = 'Keep Screen Awake';
      appendLog('Released screen wake lock');
    } else {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLockBtn.textContent = 'Screen Awake (Active)';
      appendLog('Screen wake lock active');
    }
  } catch (err) {
    appendLog(`Wake lock failed: ${err.message || err}`);
  }
});

reconnectBtn.addEventListener('click', () => {
  appendLog('Manual reconnect requested');
  connectWebSocket();
});

function handleReturnToForeground() {
  if (!hasProbed) return;
  if (!ws || ws.readyState === WebSocket.CLOSED || ws.readyState === WebSocket.CLOSING) {
    reconnectDelayMs = 1000;
    appendLog('Tab active — reconnecting immediately');
    connectWebSocket();
  } else if (ws.readyState === WebSocket.OPEN) {
    sendWs({ type: 'worker_visibility', state: 'visible' });
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.visibilityState === 'hidden') {
    sendWs({ type: 'worker_visibility', state: 'hidden' });
    appendLog('Tab backgrounded (standby)');
  } else {
    handleReturnToForeground();
  }
});

window.addEventListener('pageshow', handleReturnToForeground);
window.addEventListener('online', handleReturnToForeground);

inferenceWorker.postMessage({ type: 'probe' });
