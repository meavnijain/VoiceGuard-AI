let audioContext = null;
let mediaStream = null;
let source = null;
let processor = null;
let socket = null;

chrome.runtime.onMessage.addListener((message) => {
  if (message.action === "OFFSCREEN_START") {
    startAudio(message.streamId);
  }

  if (message.action === "OFFSCREEN_STOP") {
    stopAudio();
  }
});

async function startAudio(streamId) {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        mandatory: {
          chromeMediaSource: "tab",
          chromeMediaSourceId: streamId
        }
      },
      video: false
    });

    audioContext = new AudioContext();

    await audioContext.audioWorklet.addModule(
      "audio-processor.js"
    );

    source = audioContext.createMediaStreamSource(mediaStream);

    processor = new AudioWorkletNode(
      audioContext,
      "voiceguard-processor"
    );

    socket = new WebSocket("ws://127.0.0.1:8000/ws/audio");
    socket.binaryType = "arraybuffer";

    socket.onopen = () => {
      source.connect(processor);

      // Keep the processor running without playing captured audio.
      const silentGain = audioContext.createGain();
      silentGain.gain.value = 0;

      processor.connect(silentGain);
      silentGain.connect(audioContext.destination);
    };

    socket.onmessage = event => {
      const result = JSON.parse(event.data);

      chrome.runtime.sendMessage({
        action: "DETECTION_RESULT",
        result
      });
    };

    socket.onerror = () => {
      chrome.runtime.sendMessage({
        action: "EXTENSION_ERROR",
        error: "WebSocket connection failed."
      });
    };

    processor.port.onmessage = event => {
      if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(event.data.buffer);
      }
    };

  } catch (error) {
    chrome.runtime.sendMessage({
      action: "EXTENSION_ERROR",
      error: error.message
    });

    stopAudio();
  }
}

function stopAudio() {
  if (socket) {
    socket.close();
    socket = null;
  }

  if (processor) {
    processor.disconnect();
    processor = null;
  }

  if (source) {
    source.disconnect();
    source = null;
  }

  if (mediaStream) {
    mediaStream.getTracks().forEach(track => track.stop());
    mediaStream = null;
  }

  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
}