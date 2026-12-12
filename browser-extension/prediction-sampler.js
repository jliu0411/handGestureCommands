export function startPredictionSampler({ intervalMs, maxInFlight, capture, predict, onPrediction, onError }) {
  let inFlight = 0;
  let sequence = 0;
  let lastDelivered = 0;
  let failures = 0;
  let retryAt = 0;
  let stopped = false;

  async function sample() {
    if (inFlight >= maxInFlight || performance.now() < retryAt) return;
    const frame = capture();
    if (!frame) return;
    const id = ++sequence;
    inFlight += 1;
    let prediction;
    try {
      prediction = await predict(frame);
    } catch (error){
      if (!stopped && id > lastDelivered && ++failures === maxInFlight) {
        retryAt = performance.now() + 1200;
        failures = 0;
        onError(error);
      }
      return;
    } finally {
      inFlight -= 1;
    }
    if (stopped || id <= lastDelivered) return;
    lastDelivered = id;
    failures = 0;
    retryAt = 0;
    onPrediction(frame, prediction);
  }

  const timer = setInterval(() => void sample(), intervalMs);
  void sample();
  return () => {
    stopped = true;
    clearInterval(timer);
  };
}
