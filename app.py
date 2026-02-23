"""
Dysarthric Speech Recognition Web App
Fine-tuned Whisper Model for Dysarthric Speech with TTS
"""

import gradio as gr
import torch
import librosa
import numpy as np
import os
from transformers import WhisperProcessor, WhisperForConditionalGeneration
from gtts import gTTS
import tempfile
import shutil

# ===========================
# LOAD MODEL
# ===========================
print("=" * 60)
print("🚀 Starting Dysarthric Speech Recognition App")
print("=" * 60)

MODEL_PATH = "./whisper-dysarthria-finetuned"

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model directory not found: {MODEL_PATH}")
    exit(1)

print("🔄 Loading model...")

try:
    try:
        processor = WhisperProcessor.from_pretrained(MODEL_PATH)
    except:
        print("⚠️ Processor missing locally, loading base processor")
        processor = WhisperProcessor.from_pretrained("openai/whisper-small")

    model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    print(f"✅ Model loaded on {device.upper()}")

except Exception as e:
    print("❌ Failed to load fine-tuned model:", e)
    print("🔄 Falling back to base Whisper model")

    processor = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-small")
    device = "cpu"
    model.to(device)

# ===========================
# TEXT-TO-SPEECH FUNCTION
# ===========================
def text_to_speech(text):
    """Convert transcribed text to normalized speech audio using Google TTS"""
    if not text or text.strip() == "" or text.startswith("❌") or text.startswith("⚠️"):
        return None
    
    try:
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        output_path = temp_file.name
        temp_file.close()
        
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(output_path)
        
        print(f"✅ Generated normalized speech")
        return output_path
    except Exception as e:
        print(f"❌ TTS Error: {e}")
        return None

# ===========================
# TRANSCRIPTION FUNCTION
# ===========================
def transcribe_audio(audio_input):
    if audio_input is None:
        return "", None, None, gr.update(visible=False), gr.update(visible=False)

    try:
        print("🎵 Processing audio...")

        # Handle file path
        if isinstance(audio_input, str):
            audio, sr = librosa.load(audio_input, sr=16000, mono=True)
            original_audio_path = audio_input
        else:
            return "", None, None, gr.update(visible=False), gr.update(visible=False)

        audio = audio.astype(np.float32)

        print("🤖 Transcribing...")

        # Extract features
        input_features = processor(
            audio,
            sampling_rate=16000,
            return_tensors="pt"
        ).input_features.to(device)

        # Force English transcription
        forced_decoder_ids = processor.get_decoder_prompt_ids(
            language="en",
            task="transcribe"
        )

        # Generate text
        with torch.no_grad():
            predicted_ids = model.generate(
                input_features,
                forced_decoder_ids=forced_decoder_ids
            )

        # Decode output
        transcription = processor.batch_decode(
            predicted_ids,
            skip_special_tokens=True
        )[0].strip()

        print(f"📝 Transcription: {transcription}")
        
        # Generate normalized speech
        print("🔊 Generating normalized speech...")
        normalized_audio_path = text_to_speech(transcription)
        
        return (
            transcription, 
            original_audio_path, 
            normalized_audio_path,
            gr.update(visible=True),
            gr.update(visible=True)
        )

    except Exception as e:
        print("❌ Error:", e)
        return (
            f"❌ Error: {e}", 
            None, 
            None,
            gr.update(visible=False),
            gr.update(visible=False)
        )

def clear_all():
    return (
        None, 
        "", 
        None, 
        None,
        gr.update(visible=False),
        gr.update(visible=False)
    )

# ===========================
# GRADIO UI
# ===========================
custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
}

body {
    background: linear-gradient(135deg, #6a11cb, #2575fc) !important;
}

.gradio-container, .contain {
    background: transparent !important;
}

#title {
    text-align: center;
    color: white !important;
    font-size: 2.5em !important;
    font-weight: 700 !important;
    text-shadow: 4px 4px 8px rgba(0,0,0,0.5);
    margin: 30px 0 40px 0 !important;
}

.upload-box {
    background: rgba(0, 0, 0, 0.4) !important;
    backdrop-filter: blur(10px) !important;
    border-radius: 20px !important;
    padding: 40px !important;
    border: 3px solid rgba(255, 255, 255, 0.8) !important;
    text-align: center;
}

.audio-section {
    background: rgba(255, 255, 255, 0.1) !important;
    border-radius: 10px !important;
    padding: 15px !important;
    margin-top: 20px !important;
}

.result-section {
    background: rgba(0, 0, 0, 0.5) !important;
    border-radius: 15px !important;
    padding: 20px !important;
    margin-top: 30px !important;
}

.audio-label {
    color: #feca57 !important;
    font-weight: 700 !important;
    font-size: 1.05em !important;
    margin-bottom: 10px !important;
}

.section-title {
    color: white !important;
    font-weight: 700 !important;
    font-size: 1.3em !important;
    margin-bottom: 15px !important;
}

label {
    color: white !important;
    font-weight: 600 !important;
    font-size: 1.1em !important;
}

.file-input input[type="file"] {
    background: rgba(255, 255, 255, 0.2) !important;
    border: 2px solid rgba(255, 255, 255, 0.3) !important;
    border-radius: 12px !important;
    color: white !important;
    padding: 10px !important;
}

button.primary-btn {
    background: #ff9a9e !important;
    border: none !important;
    border-radius: 16px !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 1em !important;
    padding: 12px 24px !important;
    margin: 15px 10px !important;
    transition: all 0.3s ease !important;
    min-width: 160px !important;
    max-width: 180px !important;
}

button.secondary-btn {
    background: #2af598 !important;
    border: none !important;
    border-radius: 16px !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 1em !important;
    padding: 12px 24px !important;
    margin: 15px 10px !important;
    transition: all 0.3s ease !important;
    min-width: 120px !important;
    max-width: 140px !important;
}

button.download-btn {
    background: #feca57 !important;
    border: none !important;
    border-radius: 16px !important;
    color: #000 !important;
    font-weight: 700 !important;
    font-size: 0.95em !important;
    padding: 12px 20px !important;
    margin-top: 15px !important;
    transition: all 0.3s ease !important;
    min-width: 200px !important;
    max-width: 250px !important;
}

button:hover {
    transform: translateY(-2px) !important;
    opacity: 0.9 !important;
}

.transcription-text {
    background: rgba(255, 255, 255, 0.2) !important;
    border: 1px solid rgba(255, 255, 255, 0.3) !important;
    color: white !important;
    font-size: 1.1em !important;
    border-radius: 10px !important;
    padding: 15px !important;
    line-height: 1.6 !important;
}

.divider {
    height: 2px;
    background: rgba(255, 255, 255, 0.3);
    margin: 20px 0;
}

.center-content {
    text-align: center !important;
}
"""

with gr.Blocks(css=custom_css, title="Dysarthria Speech Normalization System") as demo:
    
    gr.HTML('<h1 id="title">Dysarthria Speech Normalization System</h1>')
    
    # Upload Section
    with gr.Column(elem_classes="upload-box"):
        audio_input = gr.File(
            label="",
            file_types=[".wav", ".mp3", ".ogg", ".m4a", ".flac"],
            elem_classes="file-input"
        )
        
        with gr.Row(elem_classes="center-content"):
            analyze_btn = gr.Button("🎤 Analyze Audio", elem_classes="primary-btn")
            clear_btn = gr.Button("🗑️ Clear", elem_classes="secondary-btn")
        
        loading_status = gr.Markdown("", visible=True)
    
    # Original Audio Section
    with gr.Column(elem_classes="audio-section", visible=False) as original_section:
        gr.HTML('<div class="audio-label">📤 Original Dysarthric Audio:</div>')
        original_audio = gr.Audio(
            label="",
            interactive=False,
            show_label=False
        )
    
    # Results Section
    with gr.Column(elem_classes="result-section", visible=False) as result_section:
        gr.HTML('<h3 class="section-title">📝 Transcription Result</h3>')
        transcription_output = gr.Textbox(
            label="",
            lines=4,
            interactive=False,
            show_label=False,
            elem_classes="transcription-text"
        )
        
        gr.HTML('<div class="divider"></div>')
        
        gr.HTML('<div class="audio-label">🔊 Normalized Speech Audio:</div>')
        normalized_audio = gr.Audio(
            label="",
            interactive=False,
            show_label=False
        )
        
        with gr.Row(elem_classes="center-content"):
            download_btn = gr.DownloadButton(
                label="⬇️ Download Normalized Audio",
                elem_classes="download-btn"
            )
    
    # Event handlers
    def analyze_with_loading(audio_file):
        if audio_file is None:
            return (
                "⚠️ Please select an audio file",
                "", None, None,
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(value=None)
            )
        
        # Show processing message
        loading_msg = "⏳ Processing... Please wait..."
        
        result = transcribe_audio(audio_file)
        
        # Update download button
        download_file = result[2] if result[2] else None
        
        return (
            "",  # Clear loading message
            result[0],  # transcription
            result[1],  # original audio
            result[2],  # normalized audio
            result[3],  # original section visibility
            result[4],  # result section visibility
            gr.update(value=download_file, visible=(download_file is not None))
        )
    
    analyze_btn.click(
        fn=lambda: "⏳ Processing... Please wait...",
        outputs=[loading_status]
    ).then(
        fn=analyze_with_loading,
        inputs=[audio_input],
        outputs=[
            loading_status,
            transcription_output,
            original_audio,
            normalized_audio,
            original_section,
            result_section,
            download_btn
        ]
    )
    
    clear_btn.click(
        fn=clear_all,
        outputs=[
            audio_input,
            transcription_output,
            original_audio,
            normalized_audio,
            original_section,
            result_section
        ]
    )

# ===========================
# RUN APP
# ===========================
if __name__ == "__main__":
    demo.launch(
        server_port=7860,
        share=True,
        show_error=True
    )