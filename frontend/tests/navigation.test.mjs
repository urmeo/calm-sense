import assert from 'node:assert/strict';
import { test } from 'node:test';
import { containNavigationFocus } from '../src/lib/navigation.ts';

test('mobile menu contains keyboard focus, closes on Escape and restores its trigger', () => {
  const listeners = new Map();
  const document = {
    activeElement: null,
    addEventListener: (type, callback) => listeners.set(type, callback),
    removeEventListener: (type) => listeners.delete(type),
  };
  class Element {
    isConnected = true;
    ownerDocument = document;
    focus() { document.activeElement = this; listeners.get('focusin')?.(); }
  }
  const originalHTMLElement = globalThis.HTMLElement;
  globalThis.HTMLElement = Element;
  try {
    const trigger = new Element();
    const first = new Element();
    const last = new Element();
    const sidebar = new Element();
    sidebar.querySelectorAll = () => [first, last];
    sidebar.contains = (element) => element === first || element === last;
    const background = { inert: false };
    trigger.focus();
    let closed = 0;
    const release = containNavigationFocus(sidebar, background, () => closed++);
    assert.equal(background.inert, true);
    assert.equal(document.activeElement, first);
    let prevented = 0;
    listeners.get('keydown')({ key: 'Tab', shiftKey: true, preventDefault: () => prevented++ });
    assert.equal(document.activeElement, last);
    listeners.get('keydown')({ key: 'Tab', shiftKey: false, preventDefault: () => prevented++ });
    assert.equal(document.activeElement, first);
    trigger.focus();
    assert.equal(document.activeElement, first);
    listeners.get('keydown')({ key: 'Escape', preventDefault: () => prevented++ });
    assert.equal(closed, 1);
    assert.equal(prevented, 3);
    release();
    assert.equal(background.inert, false);
    assert.equal(document.activeElement, trigger);
    assert.equal(listeners.size, 0);
  } finally {
    globalThis.HTMLElement = originalHTMLElement;
  }
});
