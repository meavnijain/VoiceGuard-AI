class VoiceGuardProcessor extends AudioWorkletProcessor {
  constructor() {
    super();

    this.buffer = [];
    this.inputRate = sampleRate;
    this.outputRate = 16000;

    this.step = this.inputRate / this.outputRate;
    this.position = 0;
  }

  process(inputs) {
    const input = inputs[0];

    if (!input || !input[0]) {
      return true;
    }

    const channels = input.length;
    const frames = input[0].length;

    // Convert input channels to mono.
    for (let i = 0; i < frames; i++) {
      let sample = 0;

      for (let c = 0; c < channels; c++) {
        sample += input[c][i] || 0;
      }

      this.buffer.push(sample / channels);
    }

    // Resample to 16 kHz.
    const output = [];

    while (this.position + 1 < this.buffer.length) {
      const index = Math.floor(this.position);
      const fraction = this.position - index;

      const sample =
        this.buffer[index] * (1 - fraction) +
        this.buffer[index + 1] * fraction;

      output.push(sample);

      this.position += this.step;
    }

    const consumed = Math.floor(this.position);

    this.buffer = this.buffer.slice(consumed);
    this.position -= consumed;

    if (output.length > 0) {
      this.port.postMessage(
        new Float32Array(output)
      );
    }

    return true;
  }
}

registerProcessor("voiceguard-processor", VoiceGuardProcessor);