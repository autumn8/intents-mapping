// Cross-platform ASR (automatic speech recognition) adapter.
//
// The intents pipeline takes text. Voice is just an adapter in front of it.
// Keeping this interface small means the same shape works for:
//
//   - Web:          wraps window.SpeechRecognition (this file)
//   - React Native: wraps @react-native-voice/voice or react-native-whisper
//   - Server/Node:  wraps a streaming STT client (Deepgram, Whisper, etc.)
//
// An adapter exposes:
//   isSupported() -> boolean
//   start(handlers) -> void    // handlers: { onPartial, onFinal, onError, onEnd }
//   stop() -> void
//
// onPartial fires with interim transcripts while the user is still speaking.
// onFinal fires once with the recognised utterance. onEnd fires when the
// session closes (either naturally or via stop()).

export function createWebSpeechAsr({ lang } = {}) {
  const SR =
    typeof window !== 'undefined' &&
    (window.SpeechRecognition || window.webkitSpeechRecognition);

  let rec = null;

  function isSupported() {
    return Boolean(SR);
  }

  function start({ onPartial, onFinal, onError, onEnd } = {}) {
    if (!SR) {
      onError?.(new Error('SpeechRecognition not supported in this browser'));
      return;
    }
    if (rec) stop();

    rec = new SR();
    rec.lang = lang || navigator.language || 'en-US';
    rec.interimResults = true;
    rec.continuous = false;
    rec.maxAlternatives = 1;

    let finalText = '';

    rec.onresult = (e) => {
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i];
        if (r.isFinal) finalText += r[0].transcript;
        else interim += r[0].transcript;
      }
      if (interim) onPartial?.(interim.trim());
      if (finalText) onPartial?.(finalText.trim());
    };

    rec.onerror = (e) => {
      // "no-speech" and "aborted" fire on stop() and on silence; don't treat
      // them as hard errors.
      if (e.error === 'no-speech' || e.error === 'aborted') return;
      onError?.(new Error(e.error || 'speech recognition error'));
    };

    rec.onend = () => {
      const text = finalText.trim();
      if (text) onFinal?.(text);
      onEnd?.();
      rec = null;
    };

    try {
      rec.start();
    } catch (err) {
      onError?.(err);
    }
  }

  function stop() {
    if (!rec) return;
    try {
      rec.stop();
    } catch {
      // already stopped
    }
  }

  return { isSupported, start, stop };
}

// Default export picks the right adapter for the current platform.
// On the web this is the Web Speech adapter. For React Native / Node, the
// consumer imports a different factory directly.
export function createAsr(opts) {
  return createWebSpeechAsr(opts);
}
