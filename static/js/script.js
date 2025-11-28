
let streaming = false;
let boundingBoxEnabled = true;
let zoomLevel = 1.0;

function startStream() {
    if (streaming) return;
    fetch('/start_stream')
        .then(r => {
            if (r.ok) streaming = true;
            document.getElementById('status').textContent = '🟢 Streaming...';
        });
}
function stopStream() {
    fetch('/stop_stream').then(() => {
        streaming = false;
        document.getElementById('status').textContent = '⏹️ Stopped';
    });
}
function toggleBoundingBox() {
    fetch('/toggle_bbox')
        .then(r => r.json())
        .then(data => {
            document.getElementById('bbox-status').textContent = 
                data.enabled ? '✅ ON' : '❌ OFF';
        });
}
function setZoom(level) {
    zoomLevel = level;
    document.getElementById('zoom-value').textContent = level + 'x';
    const video = document.getElementById('videoFeed');
    video.style.transform = `scale(${level})`;
    video.style.transformOrigin = 'top left';
}
function resetZoom() {
    setZoom(1.0);
}
function setResolution(mode) {
    fetch('/set_resolution', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: mode})
    });
}
        