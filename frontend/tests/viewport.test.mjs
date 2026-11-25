import assert from 'node:assert/strict';
import { test } from 'node:test';
import { zoomRange, dataZoomRange } from '../src/lib/viewport.ts';

test('invalid minimum zoom widths restore a finite full recording range', () => {
  for (const minimumWidth of [NaN, Infinity, -Infinity, -1]) {
    const range = zoomRange([20, 40], 120, 0.5, minimumWidth);
    assert.deepEqual(range, [0, 120]);
    assert.ok(range.every(Number.isFinite));
  }
});

test('valid minimum widths preserve zooming and clamp to the recording duration', () => {
  assert.deepEqual(zoomRange([0, 120], 120, 0.5, 0), [30, 90]);
  assert.deepEqual(zoomRange([0, 10], 120, 0.5, 30), [0, 30]);
  assert.deepEqual(zoomRange([0, 10], 120, 0.5, 150), [0, 120]);
});

test('zoom out preserves its requested width at recording edges', () => {
  assert.deepEqual(zoomRange([0, 10], 120, 2), [0, 20]);
  assert.deepEqual(zoomRange([110, 120], 120, 2), [100, 120]);
  assert.deepEqual(zoomRange([0, 120], 120, 2), [0, 120]);
  assert.deepEqual(zoomRange([40, 80], 120, 0.5), [50, 70]);
});

test('chart zoom events reject malformed values and clamp panning to the clip', () => {
  for (const event of [null, 1, {}, { start: '0', end: 10 }, { start: 0 },
    { start: 0, end: Infinity }, { start: 10, end: 0 }, { start: 120, end: 150 },
    { batch: [] }, { batch: [null] }, { startValue: 0, endValue: NaN }]) {
    assert.equal(dataZoomRange(event, 120), null);
  }
  assert.deepEqual(dataZoomRange({ start: -10, end: 25 }, 120), [0, 30]);
  assert.deepEqual(dataZoomRange({ startValue: 100, endValue: 140 }, 120), [100, 120]);
  assert.deepEqual(dataZoomRange({ batch: [{ start: 0, end: 100 }] }, 120), [0, 120]);
  assert.deepEqual(dataZoomRange({ batch: [{ start: 25, end: 50 }] }, 120), [30, 60]);
  assert.equal(dataZoomRange({ start: 0, end: 100 }, 0), null);
  assert.equal(dataZoomRange({ start: 0, end: 100 }, NaN), null);
});

test('repeated zoom keeps at least one sample interval and recovers invalid ranges', () => {
  let range = [0, 120];
  for (let i = 0; i < 1000; i++) range = zoomRange(range, 120, 0.5, 1 / 30);
  assert.ok(range[1] - range[0] >= 1 / 30 - 1e-12);
  assert.deepEqual(zoomRange([NaN, 10], 120, 0.5), [0, 120]);
  assert.deepEqual(zoomRange([5, 5], 120, 0.5), [0, 120]);
  assert.deepEqual(zoomRange([0, 120], 120, 0), [0, 120]);
});
