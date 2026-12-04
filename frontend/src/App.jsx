import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API = "http://127.0.0.1:8000";
const pct = (v) => `${(Number(v || 0) * 100).toFixed(1)}%`;

function Metric({ label, value, hint }) {
  return <article className="metric"><span>{label}</span><strong>{value}</strong>{hint && <small>{hint}</small>}</article>;
}
function Score({ label, value, tone }) {
  const n = Math.max(0, Math.min(100, Number(value || 0) * 100));
  return <div className="score"><div className="score-top"><span>{label}</span><b>{n.toFixed(2)}%</b></div><div className="track"><i className={tone} style={{ width: `${n}%` }} /></div></div>;
}
function App() {
  const [health, setHealth] = useState("Checking");
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);
  const [research, setResearch] = useState(null);
  const [tab, setTab] = useState("Detection");

  async function refresh() {
    try {
      const [h, hist, res] = await Promise.all([
        fetch(`${API}/health`), fetch(`${API}/history?limit=8`), fetch(`${API}/research/summary`)
      ]);
      if (!h.ok) throw new Error();
      const hd = await h.json(); setHealth(hd.model_loaded ? "Model online" : "Model loading");
      if (hist.ok) setHistory((await hist.json()).items || []);
      if (res.ok) setResearch(await res.json());
    } catch { setHealth("Backend offline"); }
  }
  useEffect(() => { refresh(); const t = setInterval(refresh, 12000); return () => clearInterval(t); }, []);

  async function analyze() {
    if (!file) return setError("Choose an audio or video file first.");
    setBusy(true); setError(""); setResult(null);
    try {
      const body = new FormData(); body.append("file", file);
      const response = await fetch(`${API}/analyze`, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Analysis failed.");
      setResult(data); await refresh();
    } catch (e) { setError(e.message || "Could not reach the backend."); }
    finally { setBusy(false); }
  }

  const stats = useMemo(() => ({
    total: history.length,
    spoof: history.filter(x => x.prediction === "SPOOF").length,
    genuine: history.filter(x => x.prediction !== "SPOOF").length
  }), [history]);
  const isSpoof = result?.prediction === "SPOOF";
  const features = result?.features;

  return <div className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">V</div><div><b>VOICEGUARD</b><small>AI FORENSICS PLATFORM</small></div></div>
      <div className="side-label">WORKSPACE</div>
      {["Overview", "Detection", "Voice Forensics", "Research Lab", "Live Monitoring", "Reports"].map(x =>
        <button key={x} className={`nav-item ${tab === x ? "active" : ""}`} onClick={() => setTab(x)}>
          <span>{({Overview:"◫",Detection:"⌕","Voice Forensics":"∿","Research Lab":"▥","Live Monitoring":"◉",Reports:"▤"})[x]}</span>{x}
        </button>)}
      <div className="side-bottom"><i className={health === "Model online" ? "green" : "red"} />{health}<small>Local research instance</small></div>
    </aside>
    <main className="content">
      <header className="topbar"><div><span className="crumb">VOICEGUARD /</span> {tab.toUpperCase()}</div><span className="prototype">RESEARCH PROTOTYPE</span></header>
      <section className="welcome"><div><div className="kicker">AUDIO AUTHENTICITY INTELLIGENCE</div><h1>{tab === "Overview" ? "System overview" : tab === "Detection" ? "Analyze a recording" : tab}</h1><p>Investigate audio authenticity with pretrained AASIST and acoustic signal analysis.</p></div><div className="model-pill"><i className={health === "Model online" ? "green" : "red"} /> AASIST · {health}</div></section>

      {tab === "Overview" && <><div className="metrics">
        <Metric label="RECENT ANALYSES" value={stats.total} hint="Latest 8 records" />
        <Metric label="SPOOF CLASSIFICATIONS" value={stats.spoof} hint="Within recent records" />
        <Metric label="BONAFIDE CLASSIFICATIONS" value={stats.genuine} hint="Within recent records" />
        <Metric label="RESEARCH PLOTS" value={research?.plots?.length ?? "—"} hint="Generated experiment figures" />
      </div><section className="panel"><div className="panel-head"><div><h2>Recent analyses</h2><p>Local analysis history</p></div><button className="quiet" onClick={refresh}>Refresh</button></div><History items={history} /></section></>}

      {tab === "Detection" && <div className="two-col">
        <section className="panel"><div className="panel-head"><div><h2>New audio examination</h2><p>Upload audio or a video containing audio.</p></div><span className="tag">AASIST</span></div>
          <label className="drop"><input type="file" accept=".wav,.m4a,.mp3,.flac,.ogg,.webm,.mp4,.mov,.mkv,audio/*,video/*" onChange={e => {setFile(e.target.files?.[0] || null);setResult(null);setError("");}}/><span className="upload-symbol">↑</span><b>{file ? file.name : "Select a recording"}</b><small>{file ? `${(file.size / 1048576).toFixed(2)} MB · Ready for analysis` : "WAV · MP3 · FLAC · M4A · MP4 · WEBM · MOV"}</small><em>Browse files</em></label>
          <button className="primary" disabled={!file || busy} onClick={analyze}>{busy ? "Analyzing audio…" : "Run authenticity analysis →"}</button>
          {busy && <div className="notice">Converting audio, extracting acoustic descriptors and running AASIST inference. Processing time depends on hardware.</div>}
          {error && <div className="error">{error}</div>}
          <div className="disclaimer">Experimental classification only. A model score is not proof that a voice is genuine or synthetic.</div>
        </section>
        <section className="panel result-panel"><div className="panel-head"><div><h2>Examination result</h2><p>Prediction and model confidence scores</p></div></div>
          {!result ? <div className="empty"><span>◎</span><b>Awaiting recording</b><small>Your analysis will appear here.</small></div> :
          <><div className={`verdict ${isSpoof ? "bad" : "good"}`}><small>MODEL CLASSIFICATION</small><strong>{result.prediction}</strong><span>{isSpoof ? "Classified as spoofed speech" : "Classified as bona fide speech"}</span></div>
            <Score label="Bona fide score" value={result.bonafide_score} tone="genuine" /><Score label="Spoof score" value={result.spoof_score} tone="spoof" />
            <div className="result-meta"><span>Duration<strong>{result.duration_seconds}s</strong></span><span>Inference<strong>{result.processing_time_seconds}s</strong></span><span>Sample rate<strong>{result.sample_rate} Hz</strong></span></div></>}
        </section>
      </div>}

      {tab === "Voice Forensics" && <section className="panel"><div className="panel-head"><div><h2>Acoustic feature examination</h2><p>Descriptors extracted from the latest analyzed recording.</p></div></div>
        {!features ? <div className="empty"><span>∿</span><b>No feature data yet</b><small>Run an analysis first to populate the forensic measurements.</small></div> :
        <><div className="metrics feature-metrics">
          <Metric label="DURATION" value={`${features.duration_seconds}s`} />
          <Metric label="MEAN PITCH" value={`${features.pitch_mean_hz} Hz`} hint="YIN estimate" />
          <Metric label="PITCH VARIATION" value={`${features.pitch_std_hz} Hz`} />
          <Metric label="SAMPLE RATE" value={`${features.sample_rate} Hz`} />
          <Metric label="SPECTRAL CENTROID" value={`${features.spectral_centroid_mean_hz} Hz`} />
          <Metric label="SPECTRAL ROLLOFF" value={`${features.spectral_rolloff_mean_hz} Hz`} />
          <Metric label="ZERO-CROSSING RATE" value={features.zero_crossing_rate_mean} />
          <Metric label="RMS ENERGY" value={features.rms_mean} />
        </div><div className="panel inset"><h3>MFCC summary</h3><p>Mean and standard deviation across 20 MFCC coefficients.</p><div className="mfcc-grid">{features.mfcc_mean.map((v,i)=><div key={i}><small>C{i+1}</small><b>{Number(v).toFixed(2)}</b></div>)}</div></div>
        <div className="disclaimer">Pitch and spectral measurements are descriptive acoustic features. They are not independent proof of deepfake status.</div></>}
      </section>}

      {tab === "Research Lab" && <><section className="panel"><div className="panel-head"><div><h2>Experimental results</h2><p>Results read from local experiment reports.</p></div><button className="quiet" onClick={refresh}>Refresh data</button></div>
        {!research ? <div className="empty">Research outputs not found.</div> : <>
          <div className="notice">{research.dataset_note}</div>
          <h3>Classical ML baselines</h3><div className="metrics">{Object.entries(research.ml_baselines).map(([name,m])=><Metric key={name} label={name.replaceAll("_"," ").toUpperCase()} value={pct(m.accuracy)} hint={`F1 spoof: ${pct(m.f1_spoof)} · n=${m.n_samples}`} />)}</div>
          <h3>Robustness evaluation</h3><div className="table-wrap"><table><thead><tr><th>Condition</th><th>Setting</th><th>Evaluated</th><th>Accuracy</th><th>Mean wall time</th></tr></thead><tbody>{research.robustness.map((r,i)=><tr key={i}><td>{r.condition}</td><td>{r.condition_value || "—"}</td><td>{r.evaluated}</td><td>{pct(r.accuracy)}</td><td>{Number(r.mean_wall_seconds).toFixed(2)}s</td></tr>)}</tbody></table></div>
          <h3>Available research plots</h3><div className="plot-list">{research.plots.map(p=><span key={p}>{p}</span>)}</div>
        </>}</section></>}

      {tab === "Live Monitoring" && <section className="panel"><div className="panel-head"><div><h2>Live audio monitoring</h2><p>WebSocket endpoint status and stream protocol.</p></div><span className="tag">WEBSOCKET</span></div><div className="notice">Backend endpoint: ws://127.0.0.1:8000/ws/audio</div><div className="metrics"><Metric label="STREAM FORMAT" value="Float32 PCM" hint="Mono · 16 kHz" /><Metric label="INFERENCE WINDOW" value="4.04 sec" hint="64,600 samples per window" /><Metric label="MODEL" value="AASIST" hint="Pretrained checkpoint" /></div><div className="disclaimer">The backend WebSocket accepts audio chunks, but a full browser microphone and extension capture workflow still requires separate end-to-end validation. This page does not claim that capture is active.</div></section>}

      {tab === "Reports" && <section className="panel"><div className="panel-head"><div><h2>Analysis history</h2><p>Saved locally in SQLite on this machine.</p></div><button className="quiet" onClick={refresh}>Refresh</button></div><History items={history} /><button className="primary compact" onClick={() => window.open(`${API}/history?limit=100`, "_blank")}>Open raw history JSON ↗</button></section>}
      <footer>VOICEGUARD AI · FINAL YEAR RESEARCH PROTOTYPE <span>Predictions may be incorrect; evaluate within the documented dataset limitations.</span></footer>
    </main>
  </div>;
}
function History({items}) {
  if (!items.length) return <div className="empty small-empty">No saved analyses yet.</div>;
  return <div className="table-wrap"><table><thead><tr><th>Recording</th><th>Prediction</th><th>Bona fide</th><th>Spoof</th><th>Duration</th></tr></thead><tbody>{items.map(x=><tr key={x.id}><td>{x.filename}</td><td><b className={x.prediction === "SPOOF" ? "red-text" : "green-text"}>{x.prediction}</b></td><td>{pct(x.bonafide_score)}</td><td>{pct(x.spoof_score)}</td><td>{x.duration_seconds}s</td></tr>)}</tbody></table></div>;
}
export default App;
