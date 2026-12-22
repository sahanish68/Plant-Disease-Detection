import { useState } from "react";

const API_URL = "http://127.0.0.1:8000/predict";

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  function chooseFile(event) {
    const selected = event.target.files?.[0];
    setResult(null);
    setError("");
    if (!selected) return;
    if (!selected.type.startsWith("image/")) {
      setError("Please choose an image file.");
      return;
    }
    setFile(selected);
    setPreview(URL.createObjectURL(selected));
  }

  async function analyze() {
    if (!file) return;
    setLoading(true);
    setError("");
    setResult(null);
    const body = new FormData();
    body.append("file", file);
    try {
      const response = await fetch(API_URL, { method: "POST", body });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction failed.");
      setResult(data);
    } catch (err) {
      setError(err.message || "Could not connect to the API. Is FastAPI running?");
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="page">
      <nav className="nav"><div className="brand"><span className="brand-icon">✿</span> LeafLens</div><span className="nav-note">CNN-powered learning project</span></nav>
      <section className="hero">
        <div className="eyebrow">PLANT HEALTH • IMAGE CLASSIFICATION</div>
        <h1>Understand your<br /><em>plant’s leaves.</em></h1>
        <p className="intro">Upload a leaf image to see what your custom CNN model predicts.</p>
      </section>

      <section className="workspace">
        <div className="upload-card">
          <div className="section-heading"><span>01</span><h2>Leaf image</h2></div>
          <label className="dropzone">
            {preview ? <img className="preview" src={preview} alt="Selected leaf preview" /> : <div className="placeholder"><div className="upload-icon">↑</div><strong>Choose a leaf image</strong><small>JPG, PNG, WEBP or BMP · up to 8 MB</small></div>}
            <input type="file" accept="image/*" onChange={chooseFile} />
          </label>
          <button className="analyze" onClick={analyze} disabled={!file || loading}>{loading ? "Analyzing…" : "Analyze leaf →"}</button>
          {error && <p className="error" role="alert">{error}</p>}
        </div>

        <div className="result-card">
          <div className="section-heading"><span>02</span><h2>Prediction</h2></div>
          {!result ? <div className="empty"><div className="empty-mark">✧</div><strong>Your result will appear here</strong><p>Choose an image and run the model to see its top prediction.</p></div> : <>
            <div className="result-label">TOP PREDICTION</div>
            <h3 className="prediction">{result.prediction.class_name.replaceAll("___", " — ").replaceAll("_", " ")}</h3>
            <div className="confidence"><strong>{(result.prediction.confidence * 100).toFixed(1)}%</strong><span>model confidence</span></div>
            <div className="meter"><div style={{ width: `${result.prediction.confidence * 100}%` }} /></div>
            <div className="result-label top-label">OTHER PREDICTIONS</div>
            <ul className="top-list">{result.top_predictions.map((item) => <li key={item.class_name}><span>{item.class_name.replaceAll("___", " — ").replaceAll("_", " ")}</span><b>{(item.confidence * 100).toFixed(1)}%</b></li>)}</ul>
            <p className="disclaimer">{result.disclaimer}</p>
          </>}
        </div>
      </section>
      <footer>Built with a custom CNN · TensorFlow + FastAPI + React <span>For educational use only</span></footer>
    </main>
  );
}
