import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readDarkMode, saveDarkMode } from '../src/lib/preferences.ts';

test('corrupt theme preferences do not crash startup or enable dark mode', () => {
  for (const saved of [null, '', '{invalid', 'null', '1', 'false', '"true"']) {
    globalThis.window = { localStorage: { getItem: () => saved } };
    assert.equal(readDarkMode(), false);
  }
  globalThis.window = { localStorage: { getItem: () => 'true' } };
  assert.equal(readDarkMode(), true);
});

test('blocked storage does not prevent theme changes', () => {
  globalThis.window = {
    get localStorage() { throw new Error('Storage blocked'); },
  };
  assert.equal(readDarkMode(), false);
  assert.doesNotThrow(() => saveDarkMode(true));
  let saved;
  globalThis.window = { localStorage: { setItem: (key, value) => { saved = [key, value]; } } };
  saveDarkMode(true);
  assert.deepEqual(saved, ['darkMode', 'true']);
});
