import { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Button,
  KeyboardAvoidingView,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { infer, warmup, type InferResult } from './src/infer';

const EXAMPLES = [
  'Pay Bob R10',
  "Swap R1 worth of USDC for btc",
  "Get Bob's address",
  'Send mom R10 worth of USDC',
];

export default function App() {
  const [status, setStatus] = useState('Loading model…');
  const [ready, setReady] = useState(false);
  const [text, setText] = useState('Pay Bob R10');
  const [result, setResult] = useState<InferResult | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    warmup()
      .then(() => { setReady(true); setStatus('Ready.'); })
      .catch((e) => setStatus(`Failed: ${String(e?.message ?? e)}`));
  }, []);

  async function classify() {
    if (!ready || !text.trim()) return;
    setBusy(true);
    setStatus('Classifying…');
    try {
      const r = await infer(text.trim());
      setResult(r);
      setStatus(`Done in ${r.latencyMs} ms`);
    } catch (e: any) {
      setStatus(`Error: ${String(e?.message ?? e)}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <KeyboardAvoidingView
      style={styles.container}
      behavior={Platform.OS === 'ios' ? 'padding' : undefined}
    >
      <ScrollView contentContainerStyle={styles.content}>
        <Text style={styles.title}>intents-mapping</Text>
        <Text style={styles.sub}>React Native demo</Text>
        <Text style={styles.status}>{status}</Text>

        <TextInput
          style={styles.input}
          value={text}
          onChangeText={setText}
          placeholder="Pay Bob R10"
          autoCapitalize="none"
          autoCorrect={false}
        />

        <Button title="Classify" onPress={classify} disabled={!ready || busy} />
        {busy && <ActivityIndicator style={{ marginTop: 8 }} />}

        <View style={styles.examples}>
          <Text style={styles.examplesHeader}>Examples</Text>
          {EXAMPLES.map((ex) => (
            <Text
              key={ex}
              style={styles.example}
              onPress={() => setText(ex)}
            >
              {ex}
            </Text>
          ))}
        </View>

        {result && (
          <View style={styles.output}>
            <Text style={styles.outputText}>
              {JSON.stringify(result, null, 2)}
            </Text>
          </View>
        )}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#111' },
  content: { padding: 20, paddingTop: 60 },
  title: { color: '#fff', fontSize: 24, fontWeight: '600' },
  sub: { color: '#888', fontSize: 14, marginBottom: 12 },
  status: { color: '#bbb', fontSize: 13, marginBottom: 12 },
  input: {
    backgroundColor: '#222', color: '#fff',
    padding: 12, borderRadius: 8, fontSize: 16, marginBottom: 12,
  },
  examples: { marginTop: 24 },
  examplesHeader: { color: '#888', fontSize: 13, marginBottom: 6 },
  example: {
    color: '#4cf', fontSize: 14, paddingVertical: 4,
    fontFamily: Platform.select({ ios: 'Menlo', android: 'monospace' }),
  },
  output: {
    marginTop: 20, backgroundColor: '#222',
    padding: 12, borderRadius: 8,
  },
  outputText: {
    color: '#ddd', fontSize: 12,
    fontFamily: Platform.select({ ios: 'Menlo', android: 'monospace' }),
  },
});
