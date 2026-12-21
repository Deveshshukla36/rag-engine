# anomaly-pipeline

Streaming anomaly detection over service telemetry. A producer pushes ~12k events/s
into Kafka; detector replicas score every event with an Isolation Forest and an LSTM
autoencoder running side by side, compare the result against a threshold learned
separately for each hour of the day, and publish alerts to Redis. A small gateway
fans those out over WebSockets to a dashboard.

```
producer ──► kafka (6 partitions, keyed by sensor) ──► detector ×3 ──► redis pub/sub ──► gateway ──► ws ──► browser
                                                      IF ║ LSTM-AE
                                                      hourly threshold
```

## Run

With Docker (full pipeline, 3 detector replicas):

```
docker compose up --build
```

Then open http://localhost:8000.

Without Docker. The gateway runs the simulator and detector in-process, with no Kafka or Redis:

```
pip install torch -r requirements.txt
python -m pipeline.train
uvicorn pipeline.gateway:app --port 8000
```

## How it works

**Data.** `pipeline/sim.py` generates 200 sensors × 4 signals (cpu, latency, rps, errors)
with AR(1) noise. Both the mean and the noise level follow a daily load curve, so
afternoons are about 1.7× noisier than nights. Injected anomalies are 3–6σ shifts
*relative to that hour's noise*, so a night-time incident is small in absolute terms.

**Models.** Both models are trained only on clean traffic (`pipeline/train.py`).
- Isolation Forest gets the current reading plus its delta from that sensor's previous one.
- The LSTM autoencoder gets the sensor's last 16 readings, and its reconstruction error on
  the newest step is the score.

Each score is z-normalised against its training distribution, and the two are averaged.
They run in a two-thread pool. sklearn and torch both drop the GIL inside their kernels,
so the threads really do overlap.

**Partitioning.** Events are keyed by sensor id, so a sensor always lands on the same
partition and therefore the same replica. That is what makes the per-sensor LSTM window
correct with several replicas.

**Thresholds.** `HourlyThreshold` keeps a 20k-score reservoir per hour bucket and alerts
above its 99.98th percentile. Scores above the threshold are clipped before being added
back, not dropped. Dropping them would remove the tail and slowly drag the threshold down.

## Measured results

All numbers come from the scripts in `bench/` and can be reproduced.

| What | Result | Command |
|---|---|---|
| Detector throughput, one replica | 21k ev/s (batch 500), 41k ev/s (batch 2000) | `python -m bench.throughput --batch 500` |
| False positives, hourly vs single global threshold, same recall | −85.7% at 80% recall, −84.6% at 90% recall | `python -m bench.eval_thresholds --recall 0.8` |
| Alert latency, event produced → rendered in browser | p50 28 ms, p95 35 ms (local mode, laptop) | shown live on the dashboard |
| Live precision / recall at default threshold | ~77% / ~72% | shown live on the dashboard |

The threshold comparison is fair: both methods start from the same calibration scores,
and one scalar offset is swept for each until it reaches the target recall. The script
also prints which hours the static threshold's false positives fall in. Almost all of
them land between 11:00 and 19:00.

The latency figure was measured without Kafka. Under `docker compose` it also includes
the Kafka hop and Redis, so measure it again there before quoting it.

## Layout

```
pipeline/  sim, models, threshold, train, producer, detector, gateway
bench/     eval_thresholds.py, throughput.py
web/       dashboard (plain canvas, no chart library)
tests/     pytest
```
