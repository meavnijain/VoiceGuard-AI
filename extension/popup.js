const status = document.getElementById("status");
const result = document.getElementById("result");
const scores = document.getElementById("scores");

document.getElementById("start").addEventListener("click", async () => {
  status.textContent = "Starting monitoring...";

  chrome.runtime.sendMessage(
    { action: "START_MONITORING" },
    response => {
      if (chrome.runtime.lastError) {
        status.textContent = chrome.runtime.lastError.message;
        return;
      }

      if (response?.success) {
        status.textContent = "Monitoring started";
      } else {
        status.textContent = response?.error || "Could not start";
      }
    }
  );
});

document.getElementById("stop").addEventListener("click", () => {
  chrome.runtime.sendMessage(
    { action: "STOP_MONITORING" },
    () => {
      status.textContent = "Monitoring stopped";
    }
  );
});

chrome.runtime.onMessage.addListener(message => {
  if (message.action === "DETECTION_RESULT") {
    const data = message.result;

    result.textContent = data.prediction || "Result received";

    scores.textContent =
      `Bonafide: ${data.bonafide_score} | Spoof: ${data.spoof_score}`;
  }

  if (message.action === "EXTENSION_ERROR") {
    status.textContent = message.error;
  }
});