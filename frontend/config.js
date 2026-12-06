// Set your Render backend URL below before deploying the frontend to Vercel, e.g.:
// window.ORCHESTRATOR_API_BASE = "https://ml-orchestrator-api.onrender.com";
window.ORCHESTRATOR_API_BASE = ["localhost", "127.0.0.1"].includes(window.location.hostname) ? "" : "https://ml-experiment-orchestrator.onrender.com"