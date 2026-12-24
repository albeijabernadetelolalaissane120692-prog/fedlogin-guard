
const scanButton = document.getElementById("scan");
const statusMessage = document.getElementById("status");
const resultSection = document.getElementById("result");

const predictionElement = document.getElementById("prediction");
const probabilityElement = document.getElementById("probability");
const riskElement = document.getElementById("risk");
const disclaimerElement = document.getElementById("disclaimer");
const scannedUrlElement = document.getElementById("scanned-url");

const API_URL = "http://127.0.0.1:8000";

scanButton.addEventListener("click", async () => {
    scanButton.disabled = true;
    resultSection.hidden = true;
    statusMessage.textContent = "Scanning website...";

    try {
        // Get the currently active browser tab
        const tabs = await chrome.tabs.query({
            active: true,
            currentWindow: true
        });

        const currentTab = tabs[0];

        if (!currentTab || !currentTab.url) {
            throw new Error("Cannot access the current website.");
        }

        const websiteURL = currentTab.url;
        scannedUrlElement.textContent = `Scanned URL: ${websiteURL}`;

        // Only scan regular websites
        if (
            !websiteURL.startsWith("http://") &&
            !websiteURL.startsWith("https://")
        ) {
            throw new Error(
                "This page cannot be scanned. Open a regular website."
            );
        }

        statusMessage.textContent = "Connecting to AI model...";

        // Send URL to FastAPI
        const response = await fetch(`${API_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                url: websiteURL
            })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(
                error.detail || "The API could not analyse this URL."
            );
        }

        const result = await response.json();

        // Display prediction
        const prediction = result.prediction.toUpperCase();
        const probability = result.phishing_probability;

        predictionElement.textContent =
            prediction === "PHISHING"
                ? "⚠️ PHISHING DETECTED"
                : "✅ LEGITIMATE WEBSITE";

        probabilityElement.textContent =
            `Phishing probability: ${(probability * 100).toFixed(2)}%`;

        riskElement.textContent =
            `Risk level: ${result.risk_level}`;

        disclaimerElement.textContent =
            result.disclaimer;

        resultSection.hidden = false;

        statusMessage.textContent = "Analysis completed.";

    } catch (error) {
        statusMessage.textContent = `Error: ${error.message}`;

    } finally {
        scanButton.disabled = false;
    }
});
