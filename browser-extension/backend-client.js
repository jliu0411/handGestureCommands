import { API_ENDPOINTS } from './config.js';

export async function checkGestureBackend(request, api, signal) {
  const health = await request(api, '/health', {}, signal);
  if (health?.model_ready !== true) return null;

  const model = await request(api, '/models', {}, signal);
  if (model?.loaded !== true || model.model_name !== 'random_forest') return null;

  return { api, fingerCountAvailable: model.capabilities?.finger_count === true };
}

export async function findGestureBackend(request, signal, { waitForRender = false } = {}) {
  let legacy = false;

  for (const api of API_ENDPOINTS) {
    signal?.throwIfAborted();

    const startupTimeout = waitForRender && api.startsWith('https:')
      ? AbortSignal.timeout(75_000)
      : null;
    const requestSignal = startupTimeout && signal
      ? AbortSignal.any([startupTimeout, signal])
      : startupTimeout ?? signal;

    do {
      try {
        const backend = await checkGestureBackend(request, api, requestSignal);
        if (backend?.fingerCountAvailable) return backend;
        if (backend) {
          legacy = true;
          break;
        }
      } catch {
        signal?.throwIfAborted();
      }

      if (!startupTimeout || requestSignal.aborted) break;

      await new Promise(resolve => {
        const timer = setTimeout(finish, 2000);

        function finish() {
          clearTimeout(timer);
          requestSignal.removeEventListener('abort', finish);
          resolve();
        }

        requestSignal.addEventListener('abort', finish, { once: true });
      });
    } while (!requestSignal.aborted);

    signal?.throwIfAborted();
  }

  if (legacy) throw new Error('Restart FastAPI from this checkout to enable finger counting.');
  throw new Error('Gesture API unavailable on localhost or Render. Try again.');
}