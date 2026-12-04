let monitoring = false;

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.action === "START_MONITORING") {
    startMonitoring()
      .then(() => sendResponse({ success: true }))
      .catch(error => sendResponse({
        success: false,
        error: error.message
      }));

    return true;
  }

  if (message.action === "STOP_MONITORING") {
    stopMonitoring()
      .then(() => sendResponse({ success: true }));

    return true;
  }
});

async function startMonitoring() {
  if (monitoring) return;

  const [tab] = await chrome.tabs.query({
    active: true,
    currentWindow: true
  });

  if (!tab || !tab.id) {
    throw new Error("No active tab found.");
  }

  const streamId = await chrome.tabCapture.getMediaStreamId({
    targetTabId: tab.id
  });

  const offscreenUrl = chrome.runtime.getURL("offscreen.html");

  const existingContexts = await chrome.runtime.getContexts({
    contextTypes: ["OFFSCREEN_DOCUMENT"],
    documentUrls: [offscreenUrl]
  });

  if (existingContexts.length === 0) {
    await chrome.offscreen.createDocument({
      url: "offscreen.html",
      reasons: ["USER_MEDIA"],
      justification: "Process authorized browser tab audio for deepfake detection."
    });
  }

  chrome.runtime.sendMessage({
    action: "OFFSCREEN_START",
    streamId
  });

  monitoring = true;
}

async function stopMonitoring() {
  chrome.runtime.sendMessage({
    action: "OFFSCREEN_STOP"
  });

  monitoring = false;
}