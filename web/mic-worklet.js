// Runs in the AudioContext created at 16 kHz (the browser resamples the mic), converts to
// int16 and posts 512-sample frames: exactly Silero VAD's window, so the server never re-slices.
class MicFrames extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buf = new Int16Array(512);
    this.n = 0;
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === 512) {
        this.port.postMessage(this.buf.buffer, [this.buf.buffer]);
        this.buf = new Int16Array(512);
        this.n = 0;
      }
    }
    return true;
  }
}
registerProcessor('mic-frames', MicFrames);
