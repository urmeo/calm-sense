import assert from 'node:assert/strict';
import { test } from 'node:test';
import { ancillaryBenchmarkNotice, formatPercent, matchedGap } from '../src/lib/benchmarks.ts';

test('benchmarks without ancillary snapshots do not show a notice', () => {
  assert.equal(ancillaryBenchmarkNotice({}), null);
  assert.equal(ancillaryBenchmarkNotice({ benchmark_protocol_version: 2 }), null);
});

test('unverified snapshots retain their labels and remove duplicate sections', () => {
  assert.equal(ancillaryBenchmarkNotice({
    benchmark_protocol_version: 2,
    unverified_sections: ['calibration', 'cross_dataset', 'wrist', 'shap', 'calibration', 'custom analysis'],
  }), 'Additional snapshots lack verified linkage to this benchmark: calibration, transfer, wrist comparison, SHAP, custom analysis.');
});

test('current protocols infer missing ancillary verification but respect an explicit empty list', () => {
  for (const version of [2, 3]) {
    const metadata = {
      benchmark_protocol_version: version, calibration: {}, wrist: {}, shap: [], cross_dataset: null,
    };
    assert.equal(ancillaryBenchmarkNotice(metadata),
      'Additional snapshots lack verified linkage to this benchmark: SHAP, wrist comparison, calibration.');
    assert.equal(ancillaryBenchmarkNotice({ ...metadata, unverified_sections: [] }), null);
  }
});

test('missing or historical protocols use only explicitly recorded unverified sections', () => {
  for (const version of [undefined, 1, NaN, Infinity, 2.1, -1]) {
    const metadata = { benchmark_protocol_version: version, calibration: {} };
    assert.equal(ancillaryBenchmarkNotice(metadata), null);
    assert.equal(ancillaryBenchmarkNotice({ ...metadata, unverified_sections: ['calibration'] }),
      'Additional snapshots lack verified linkage to this benchmark: calibration.');
  }
});

test('missing or nonfinite comparison metrics remain unavailable rather than zero', () => {
  for (const value of [undefined, null, NaN, Infinity]) {
    assert.equal(formatPercent(value), 'Unavailable');
    assert.equal(matchedGap(value, 0.9), undefined);
    assert.equal(matchedGap(0.8, value), undefined);
  }
  assert.equal(formatPercent(0), '0.0%');
  assert.equal(formatPercent(0.9132857382783859), '91.3%');
  assert.ok(Math.abs(matchedGap(0.9, 0.85) + 5) < 1e-10);
});
