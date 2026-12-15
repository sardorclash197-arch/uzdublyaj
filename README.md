# UzDublyaj — Oʻzbekcha dublyaj

Phone app (PWA / Android APK) that lets you watch YouTube videos with an Uzbek voice,
or translate your own videos into Uzbek.

* **YouTube havola** — the video plays in YouTube's own player; the server reads the video's
  subtitles, translates them into Uzbek and plays an Uzbek voice in sync.
* **Mening videom** — upload a video, get it back dubbed in Uzbek (needs `GROQ_API_KEY` on the light server).

## Run on Render (free)
Uses `render.yaml` → `Dockerfile.light` (512 MB is enough: no local AI models).

## Run on a bigger server
`Dockerfile` (local Whisper + NLLB models, 12 GB RAM recommended).
