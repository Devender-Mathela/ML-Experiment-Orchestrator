const isLocal = ["localhost", "127.0.0.1"].includes(window.location.hostname);
window.ORCHESTRATOR_API_BASE = isLocal ? "" : "https://ml-experiment-orchestrator.onrender.com";
