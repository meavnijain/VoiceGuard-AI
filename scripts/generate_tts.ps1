Add-Type -AssemblyName System.Speech

$root = "D:\VoiceGuard-AI"
$output = Join-Path $root "datasets\custom_dataset\spoof\windows_tts_01"

New-Item -ItemType Directory -Force $output | Out-Null

$sentences = @(
    "Hello, how are you today?",
    "My name is Alex and I am speaking now.",
    "The weather is pleasant this morning.",
    "Please call me when you reach home.",
    "Artificial intelligence is changing technology.",
    "I will meet you tomorrow at the office.",
    "This is a sample voice recording.",
    "The train will arrive in ten minutes.",
    "Can you please repeat that sentence?",
    "Today is a good day to learn something new.",
    "Voice security is becoming increasingly important.",
    "Please send me the project details.",
    "I am testing an audio detection application.",
    "The meeting starts at eleven in the morning.",
    "Technology helps us solve difficult problems.",
    "We are building a voice deepfake detector.",
    "The library is open until six in the evening.",
    "I would like to confirm the appointment.",
    "Please listen carefully to this recording.",
    "Thank you for using VoiceGuard AI."
)

$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer

try {
    $voices = $synth.GetInstalledVoices()

    if ($voices.Count -eq 0) {
        throw "No Windows speech voices are installed."
    }

    Write-Host "Available voices:"
    $voices | ForEach-Object {
        Write-Host $_.VoiceInfo.Name
    }

    $synth.Rate = 0
    $synth.Volume = 100

    for ($i = 0; $i -lt $sentences.Count; $i++) {
        $filename = "fake_{0:D3}.wav" -f ($i + 1)
        $path = Join-Path $output $filename

        $synth.SetOutputToWaveFile($path)
        $synth.Speak($sentences[$i])
        $synth.SetOutputToNull()

        Write-Host "Created: $filename"
    }
}
finally {
    $synth.Dispose()
}

Write-Host "Synthetic dataset generation complete."