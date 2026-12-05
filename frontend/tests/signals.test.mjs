import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readSignalRecording, recordingDuration, signalPoints, conditionSegments } from '../src/lib/signals.ts';

const recording = () => ({
  time: [0, 0.5, 1],
  ecg: [1, 2, 3], eda: [1, 2, 3], temp: [30, 31, 32],
  accX: [0, 0, 0], accY: [0, 0, 0], accZ: [1, 1, 1],
  conditions: ['Baseline', 'Stress', 'Stress'],
});

test('signal validation rejects holes in every sample channel and condition array', () => {
  for (const channel of ['time', 'ecg', 'eda', 'temp', 'accX', 'accY', 'accZ', 'conditions']) {
    const value = recording();
    delete value[channel][1];
    assert.equal(readSignalRecording(value), null, channel);
  }
});

test('signal validation rejects channels with only a length and no samples', () => {
  for (const channel of ['ecg', 'eda', 'temp', 'accX', 'accY', 'accZ', 'conditions']) {
    assert.equal(readSignalRecording({ ...recording(), [channel]: Array(3) }), null, channel);
  }
});

test('signal validation preserves all dense samples and conditions', () => {
  const value = recording();
  assert.equal(readSignalRecording(value), value);
  assert.deepEqual(value.conditions, ['Baseline', 'Stress', 'Stress']);
});

test('signal points break independent clips without removing measured samples', () => {
  const value = recording();
  assert.deepEqual(signalPoints(value, 'ecg'), [[0, 1], [0.25, null], [0.5, 2], [1, 3]]);
  value.conditions = ['Baseline', 'Baseline', 'Baseline'];
  assert.deepEqual(signalPoints(value, 'ecg'), [[0, 1], [0.5, 2], [1, 3]]);
});

test('signal clips require aligned finite channels and increasing display times', () => {
  assert.equal(readSignalRecording(null), null);
  assert.equal(readSignalRecording({}), null);
  for (const changes of [{ time: [] }, { time: [0] }, { time: [0, 0, 1] },
    { time: [0, 1, 0.5] }, { time: [0, 0.5, NaN] }, { eda: [1, 2] },
    { accZ: [0, Infinity, 1] }, { ecg: [true, 2, 3] },
    { conditions: ['Baseline'] }, { conditions: [1, 'Stress', 'Stress'] }]) {
    assert.equal(readSignalRecording({ ...recording(), ...changes }), null);
  }
  const value = readSignalRecording(recording());
  assert.equal(recordingDuration(value), 1.5);
  assert.deepEqual(conditionSegments(value), [
    { name: 'Baseline', x0: 0, x1: 0.5 }, { name: 'Stress', x0: 0.5, x1: 1.5 },
  ]);
});

test('saved signal exports are valid, cover each clip, and keep every sample', async () => {
  const { default: recordings } = await import('../../outputs/dashboard/signals.ts');
  assert.ok(Object.keys(recordings).length > 0);
  for (const value of Object.values(recordings)) {
    const recording = readSignalRecording(value);
    assert.ok(recording);
    const segments = conditionSegments(recording);
    assert.equal(segments[0].x0, 0);
    assert.equal(segments.at(-1).x1, recordingDuration(recording));
    for (let i = 1; i < segments.length; i++) assert.equal(segments[i].x0, segments[i - 1].x1);
    const joins = segments.length - 1;
    for (const channel of ['ecg', 'eda', 'temp', 'accX', 'accY', 'accZ']) {
      const points = signalPoints(recording, channel);
      assert.equal(points.filter(([, sample]) => sample === null).length, joins);
      assert.deepEqual(points.filter(([, sample]) => sample !== null),
        recording.time.map((time, index) => [time, recording[channel][index]]));
    }
  }
});
