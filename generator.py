import json
import os

MODEL_FILE = "model_data.json"
OUTPUT_FILE = "spam_classifier.html"

def generate_web_app():
    if not os.path.exists(MODEL_FILE):
        print(f"Error: {MODEL_FILE} not found. Please run train.py first.")
        return
        
    with open(MODEL_FILE, 'r') as f:
        model_data = json.load(f)
        
    vocab_weights = model_data["weights"]
    idfs = model_data["idfs"]
    model_bias = model_data["bias"]
    accuracy_metrics = model_data["metrics"]

    # Serializing ML configurations into safe client-side structures
    model_json = json.dumps({
        "weights": vocab_weights,
        "idfs": idfs,
        "bias": model_bias,
        "metrics": accuracy_metrics
    }, indent=2)
    
    html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>Spam Mail Detection System</title>
    <style>
        :root {{
            --bg-main: #f3f4f6; --card-bg: #ffffff;
            --text-main: #1f2937; --text-muted: #4b5563;
            --accent-spam: #ef4444; --accent-ham: #10b981;
            --border-color: #e5e7eb;
        }}
        body {{ font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; background: var(--bg-main); color: var(--text-main); margin: 0; padding: 40px 20px; line-height: 1.6; }}
        .container {{ max-width: 1000px; margin: 0 auto; }}
        .grid {{ display: grid; grid-template-columns: 2fr 1fr; gap: 24px; margin-top: 30px; }}
        .card {{ background: var(--card-bg); padding: 24px; border-radius: 12px; box-shadow: 0 10px 15px -3px rgba(0,0,0,0.05), 0 4px 6px -2px rgba(0,0,0,0.025); border: 1px solid var(--border-color); }}
        textarea {{ width: 100%; height: 120px; background: #f9fafb; border: 1px solid var(--border-color); color: var(--text-main); border-radius: 8px; padding: 16px; box-sizing: border-box; resize: none; font-size: 1rem; transition: border-color 0.2s, box-shadow 0.2s; }}
        textarea:focus {{ outline: none; border-color: #3b82f6; box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.1); }}
        h2 {{ color: #111827; font-size: 2rem; margin-bottom: 5px; }}
        h3 {{ color: #1f2937; margin-top: 0; margin-bottom: 15px; border-bottom: 1px solid var(--border-color); padding-bottom: 10px; }}
        h4 {{ color: #4b5563; margin-top: 20px; margin-bottom: 10px; }}
        .badge {{ padding: 8px 16px; border-radius: 20px; font-weight: 600; display: inline-block; margin-top: 15px; color: white; box-shadow: 0 2px 4px rgba(0,0,0,0.1); font-size: 1.1rem; }}
        .badge-spam {{ background: var(--accent-spam); }}
        .badge-ham {{ background: var(--accent-ham); }}
        .word-highlight {{ display: inline-block; margin: 2px; padding: 2px 6px; border-radius: 6px; }}
        button {{
            background: #f3f4f6; color: #1f2937; border: 1px solid var(--border-color); padding: 12px 16px; border-radius: 8px; cursor: pointer;
            margin-top: 10px; display: block; width: 100%; text-align: left; transition: background 0.2s; font-size: 0.95rem;
        }}
        button:hover {{ background: #e5e7eb; }}
    </style>
</head>
<body>
    <div class="container">
        <h2>🛡️ Spam Mail Detection System</h2>
        
        <div class="grid">
            <div class="card">
                <h3>Interactive Text Sandbox</h3>
                <textarea id="messageInput" placeholder="Paste your suspicious text or SMS here..."></textarea>
                <div id="resultArea"></div>
                <h4>Explainable ML View (Word Weight Map)</h4>
                <div id="wordMap" style="line-height: 2;"></div>
            </div>
            
            <div class="card">
                <h3>Model Performance</h3>
                <p>Accuracy: <strong style="color:var(--accent-ham);">{accuracy_metrics['accuracy']}%</strong></p>
                <p>Precision: <strong>{accuracy_metrics['precision']}%</strong></p>
                <p>Recall: <strong>{accuracy_metrics['recall']}%</strong></p>
                <div style="margin-top:20px; border-top: 1px solid #334155; padding-top:10px;">
                    <h4>Quick Testing Samples</h4>
                    <button onclick="loadSample(0)">💰 Claim Prize Offer</button>
                    <button onclick="loadSample(1)">Hey, are we still meeting today?</button>
                    <button onclick="loadSample(2)">URGENT! We are trying to contact you.</button>
                </div>
            </div>
        </div>
    </div>

    <script>
        const modelData = {model_json};
        
        function analyzeText(text) {{
            const words = text.toLowerCase().replace(/[^a-z0-9\\s]/g, '').split(/\\s+/).filter(w => w.length > 0);
            let score = modelData.bias;
            let explanationHtml = "";

            words.forEach(word => {{
                let weight = modelData.weights[word] || 0;
                let idf = modelData.idfs[word] || 0;
                
                let effect = 0;
                if (weight !== 0 && idf !== 0) {{
                     // Calculate TF inside this document (TF = count / total_words)
                     // Since we process word by word for highlight, we'll approximate the effect per instance.
                     // The actual score requires calculating TF first.
                     let count = words.filter(w => w === word).length;
                     let tf = count / words.length;
                     // We only add to score once per unique word to match training logic if we do it globally,
                     // but to map exactly with Logistic regression: score = bias + sum(tf * idf * weight)
                }}
            }});
            
            // To be perfectly accurate to our training:
            // 1. Calculate TF for each unique word
            // 2. TF-IDF = TF * IDF
            // 3. Score = sum(TF-IDF * weight)
            
            let uniqueWords = [...new Set(words)];
            score = modelData.bias;
            let wordEffects = {{}};
            
            uniqueWords.forEach(word => {{
                let count = words.filter(w => w === word).length;
                let tf = count / words.length;
                let idf = modelData.idfs[word] || 0;
                let weight = modelData.weights[word] || 0;
                let effect = tf * idf * weight;
                score += effect;
                wordEffects[word] = effect;
            }});

            words.forEach(word => {{
                let effect = wordEffects[word] || 0;
                let color = "transparent";
                if(effect > 0.05) color = "rgba(239, 68, 68, 0.4)"; // Spam indicator (Red)
                else if(effect < -0.05) color = "rgba(34, 197, 94, 0.4)"; // Ham indicator (Green)
                
                explanationHtml += `<span class="word-highlight" style="background:${{color}}" title="Effect: ${{effect.toFixed(4)}}">${{word}}</span> `;
            }});

            // Sigmoid activation formula applied locally in browser scope
            const probability = 1 / (1 + Math.exp(-score));
            const isSpam = probability > 0.5;
            
            document.getElementById('resultArea').innerHTML = `
                <div class="badge ${{isSpam ? 'badge-spam' : 'badge-ham'}}">
                    ${{isSpam ? '🚨 SPAM DETECTED' : '✅ SAFE (NOT SPAM)'}} (${{(probability * 100).toFixed(1)}}%)
                </div>
            `;
            document.getElementById('wordMap').innerHTML = explanationHtml || "Type something to generate matrix correlations...";
        }}

        document.getElementById('messageInput').addEventListener('input', (e) => analyzeText(e.target.value));
        
        const samples = [
            "URGENT! Your mobile number has won a £2,000 prize bonus! Call 09061701461 to claim now. Quick entry box text.",
            "Hey buddy, just wanted to check if you finalized the codebase for the college project submission tomorrow?",
            "Reply to win £100 weekly! Where will the 2006 FIFA World Cup be held? Send STOP to 87239 to end service"
        ];
        function loadSample(idx) {{
            document.getElementById('messageInput').value = samples[idx];
            analyzeText(samples[idx]);
        }}
        
        // Initialize empty
        analyzeText("");
    </script>
</body>
</html>
"""
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write(html_template)
    print(f"Successfully generated self-contained '{OUTPUT_FILE}' application!")

if __name__ == "__main__":
    generate_web_app()
