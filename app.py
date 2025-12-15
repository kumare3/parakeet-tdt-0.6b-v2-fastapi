"""
Parakeet TDT 0.6B v2 Speech-to-Text Service - Flyte 2.0 Wrapper

This module provides a Flyte 2.0 deployment wrapper for the Parakeet-TDT
speech transcription service. It wraps the existing FastAPI application
with Flyte's deployment and management capabilities.

Features:
- Real-time WebSocket transcription (/ws endpoint)
- Batch file transcription (/transcribe, /audio/transcriptions endpoints)
- OpenAI-compatible API endpoints
- GPU-accelerated inference with NVIDIA Parakeet model
- Configurable batch processing and VAD chunking
"""

import logging
import pathlib
from pathlib import Path

import flyte
from flyte.app.extras import FastAPIAppEnvironment

# Import the existing FastAPI app
from parakeet_service.main import create_app

# Create the FastAPI application
app = create_app()

# Build Docker image with requirements.txt and system dependencies
image = (
    flyte.Image.from_debian_base(name="parakeet-tdt", python_version=(3, 12))
    .with_apt_packages("ffmpeg")  # Required for audio processing
    .with_requirements(Path(__file__).parent / "requirements.txt")
)

# Configure Flyte environment for deployment
env = FastAPIAppEnvironment(
    name="parakeet-tdt-transcription",
    app=app,
    description="High-accuracy English speech-to-text service powered by NVIDIA Parakeet-TDT 0.6B v2 model.",
    image=image,
    # Resource allocation - GPU required for model inference
    resources=flyte.Resources(
        cpu=4,
        memory="8Gi",
        gpu=1,  # NVIDIA GPU required for Parakeet model
    ),
    requires_auth=False,  # Set to True if authentication is needed
)


@env.app.get("/info")
async def app_info() -> dict:
    """
    Get information about the deployed Flyte app.

    Returns deployment metadata including endpoint URL and service status.
    """
    return {
        "service": "Parakeet-TDT 0.6B v2 Speech Transcription",
        "version": "0.0.1",
        "model": "nvidia/parakeet-tdt-0.6b-v2",
        "endpoint": getattr(env, "endpoint", "Not deployed"),
        "features": [
            "Real-time WebSocket transcription",
            "Batch file transcription",
            "OpenAI-compatible API",
            "Word/char/segment timestamps",
            "VAD-based audio chunking",
        ],
        "routes": {
            "websocket": "/ws",
            "transcribe": "/transcribe",
            "openai_compatible": "/audio/transcriptions",
            "health": "/healthz",
            "debug": "/debug/cfg",
            "info": "/info",
        },
    }


if __name__ == "__main__":
    # Initialize Flyte from configuration
    flyte.init_from_config(
        root_dir=pathlib.Path(__file__).parent,
        log_level=logging.INFO,
    )

    print("=" * 70)
    print("🎤 Parakeet-TDT 0.6B v2 Speech Transcription Service")
    print("=" * 70)
    print("\nModel: nvidia/parakeet-tdt-0.6b-v2")
    print("Features: High-accuracy English STT with optional timestamps")
    print("\n📍 Available Endpoints:")
    print("   WS   /ws                      - WebSocket real-time transcription")
    print("   POST /transcribe              - Batch file transcription")
    print("   POST /audio/transcriptions    - OpenAI-compatible endpoint")
    print("   GET  /healthz                 - Health check")
    print("   GET  /debug/cfg               - Model configuration")
    print("   GET  /info                    - Service information")
    print("\n" + "=" * 70)
    print("\nDeploying to Flyte...\n")

    # Deploy the application
    app = flyte.serve(env)
    print(f"App {app.endpoint}, {app.url}")
