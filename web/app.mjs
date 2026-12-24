import { Forest, Recognizer, readExamples, toFrame } from "./libras.mjs";

const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/holistic@0.5.1675471629/";
const MEDIAPIPE_HASH = "sha384-uPgv3xhUPhBy7PuniMrm0xGTB8Wme5XMJWg98sFaqvxMAbPeOSa2De2R46nuG8Sw";
const ARMS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24]];
const FINGERS = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
  [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20]];

const $ = (id) => document.getElementById(id);
const canvas = $("tela");
const pen = canvas.getContext("2d");
const capitalize = (word) => word[0].toUpperCase() + word.slice(1);
const percent = (value, digits = 0) => `${(value * 100).toFixed(digits).replace(".", ",")}%`;

let session = 0; // muda a cada câmera ou exemplo; o que for da sessão anterior para sozinho
let stream = null;
const history = [];

async function get(name, kind) {
  const response = await fetch(name);
  if (!response.ok) throw new Error(`${name}: ${response.status}`);
  return response[kind]();
}

const ready = (async () => {
  const [info, model, samples] = await Promise.all([
    get("modelo.json", "json"), get("modelo.bin", "arrayBuffer"), get("exemplos.bin", "arrayBuffer"),
  ]);
  $("acuracia").textContent = percent(info.session_accuracy, 1);
  return { info, forest: new Forest(model, info.trees, info.classes), examples: readExamples(samples, info) };
})();

function status(text) {
  if ($("estado").textContent !== text) $("estado").textContent = text;
}

// O celular só libera som depois de um toque, e só para o elemento que tocou nessa hora.
// Por isso a página usa sempre o mesmo elemento, liberado no primeiro toque com um áudio mudo.
const player = new Audio();
const voices = {}; // áudios já baixados, para a resposta sair na hora

const voiceFile = (name) => voices[name] ?? `voz/${name}.mp3`;

async function preloadVoices(names) {
  await Promise.allSettled(names.map(async (name) => {
    voices[name] = URL.createObjectURL(await get(`voz/${name}.mp3`, "blob"));
  }));
}

async function play(name) {
  player.src = voiceFile(name);
  try {
    await player.play();
    return true;
  } catch (error) {
    return error.name === "AbortError"; // outro áudio entrou no lugar deste
  }
}

async function unlockSound() {
  document.removeEventListener("click", unlockSound, true);
  if (!(await play("silencio"))) document.addEventListener("click", unlockSound, true);
}
document.addEventListener("click", unlockSound, true);

async function speak(word) {
  if (!$("voz").checked) return;
  $("ouvir").textContent = (await play(word)) ? "Ouvir de novo" : "Tocar o som";
}

function answer({ sign, confidence }) {
  $("sinal").textContent = capitalize(sign);
  $("sinal").classList.remove("vazio");
  $("barra").style.width = percent(confidence);
  $("confianca").textContent = `Confiança: ${percent(confidence)}`;
  history.unshift(capitalize(sign));
  history.length = Math.min(history.length, 5);
  $("ultimos").textContent = history.join(", ");
  $("ouvir").hidden = false;
  $("ouvir").dataset.sinal = sign;
  speak(sign);
}

function clearAnswer() {
  $("sinal").textContent = "Nenhum ainda";
  $("sinal").classList.add("vazio");
  $("barra").style.width = "0";
  $("confianca").textContent = "\u00a0";
  $("ouvir").hidden = true;
}

// A imagem é desenhada espelhada, como um espelho, mas analisada sem espelhar.
function draw(frame, image) {
  const { width, height } = canvas;
  pen.setTransform(-1, 0, 0, 1, width, 0);
  if (image) pen.drawImage(image, 0, 0, width, height);
  else {
    pen.fillStyle = "#181411";
    pen.fillRect(0, 0, width, height);
  }
  const point = (i) => [frame[i * 2] * width, frame[i * 2 + 1] * height];
  const seen = (i) => frame[i * 2] !== 0 || frame[i * 2 + 1] !== 0;
  const lines = (links, offset, color, size) => {
    pen.strokeStyle = color;
    pen.lineWidth = size;
    pen.lineCap = "round";
    pen.beginPath();
    for (const [a, b] of links) {
      if (!seen(a + offset) || !seen(b + offset)) continue;
      pen.moveTo(...point(a + offset));
      pen.lineTo(...point(b + offset));
    }
    pen.stroke();
  };
  lines(ARMS, 0, "#fdfbf7", 5);
  lines(FINGERS, 33, "#f77a35", 4);
  lines(FINGERS, 54, "#f77a35", 4);
  if (!image && seen(0)) {
    const [x, y] = point(0);
    const size = Math.abs(point(7)[0] - point(8)[0]) * 0.62;
    pen.strokeStyle = "#fdfbf7";
    pen.lineWidth = 5;
    pen.beginPath();
    pen.ellipse(x, y - size * 0.1, size, size * 1.3, 0, 0, Math.PI * 2);
    pen.stroke();
  }
}

function stopCamera() {
  session++;
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  $("desligar").hidden = true;
}

function markExample(sign) {
  for (const button of $("sinais").children) {
    button.setAttribute("aria-pressed", String(button.dataset.sinal === sign));
  }
}

async function playExample(sign) {
  stopCamera();
  const mine = session;
  const { forest, examples } = await ready;
  if (mine !== session) return;
  const frames = examples[sign];
  markExample(sign);
  clearAnswer();
  $("convite").hidden = true;
  $("ligar").textContent = "Ligar a câmera";
  $("mesa").scrollIntoView({ block: "nearest", behavior: "smooth" });
  status(`Exemplo: ${sign}`);
  const start = performance.now();
  const step = () => {
    if (mine !== session) return;
    const t = Math.floor((performance.now() - start) / (4000 / frames.length));
    draw(frames[Math.min(t, frames.length - 1)]);
    if (t < frames.length) return void requestAnimationFrame(step);
    answer(forest.best(frames));
    status("Agora tente com a câmera");
    $("convite").hidden = false;
    $("convite").classList.add("embaixo");
    $("convite").querySelector("p").hidden = true;
  };
  step();
}

function loadScript() {
  if (window.Holistic) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    Object.assign(script, { src: `${MEDIAPIPE}holistic.js`, integrity: MEDIAPIPE_HASH, crossOrigin: "anonymous" });
    script.onload = resolve;
    script.onerror = () => reject(new Error("não consegui baixar o MediaPipe"));
    document.head.append(script);
  });
}

let tracker = null;
let onResults = () => {};
async function loadTracker() {
  if (tracker) return tracker;
  await loadScript();
  const holistic = new window.Holistic({ locateFile: (file) => MEDIAPIPE + file });
  holistic.setOptions({ modelComplexity: 1, minDetectionConfidence: 0.5, minTrackingConfidence: 0.5 });
  holistic.onResults((results) => onResults(results));
  await holistic.initialize();
  return (tracker = holistic);
}

const CAMERA_ERRORS = {
  NotAllowedError: "A câmera está bloqueada. Libere o acesso no navegador e tente de novo.",
  NotFoundError: "Nenhuma câmera encontrada. Você ainda pode ver os exemplos.",
  NotReadableError: "Outro programa está usando a câmera. Feche-o e tente de novo.",
};

async function startCamera() {
  stopCamera();
  const mine = session;
  markExample(null);
  clearAnswer();
  $("ligar").disabled = true;
  try {
    status("Aguardando a câmera");
    if (!navigator.mediaDevices) throw new Error("este navegador não libera a câmera nesta página");
    const media = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" }, audio: false,
    });
    if (mine !== session) return void media.getTracks().forEach((track) => track.stop());
    stream = media;
    $("ligar").textContent = "Preparando";
    status("Baixando o modelo. No primeiro acesso, demora um pouco.");
    const video = Object.assign(document.createElement("video"), { srcObject: media, muted: true, playsInline: true });
    const [{ info, forest }, holistic] = await Promise.all([ready, loadTracker(), video.play()]);
    if (mine !== session) return;

    // Recorte central em 4:3, a proporção das gravações de treino.
    const crop = Object.assign(document.createElement("canvas"), { width: 640, height: 480 });
    const cropPen = crop.getContext("2d");
    const recognizer = new Recognizer((frames) => forest.best(frames), info.threshold);
    onResults = (results) => {
      if (mine !== session) return;
      const frame = toFrame(results);
      const found = recognizer.update(frame, performance.now() / 1000);
      draw(frame, crop);
      if (found) answer(found);
      status(recognizer.status);
    };
    holistic.reset();

    let lastTime = -1;
    while (mine === session) {
      if (video.currentTime !== lastTime && video.videoWidth) {
        lastTime = video.currentTime;
        const width = Math.min(video.videoWidth, (video.videoHeight * 4) / 3);
        const height = Math.min(video.videoHeight, (width * 3) / 4);
        cropPen.drawImage(video, (video.videoWidth - width) / 2, (video.videoHeight - height) / 2,
          width, height, 0, 0, 640, 480);
        await holistic.send({ image: crop });
        if (mine === session) {
          $("convite").hidden = true;
          $("desligar").hidden = false;
        }
      }
      await new Promise(requestAnimationFrame);
    }
  } catch (error) {
    if (mine !== session) return;
    stopCamera();
    $("convite").hidden = false;
    status(CAMERA_ERRORS[error.name] ?? `Não deu certo: ${error.message}. Recarregue a página.`);
  } finally {
    $("ligar").disabled = false;
    $("ligar").textContent = "Ligar a câmera";
  }
}

$("ligar").addEventListener("click", startCamera);
$("desligar").addEventListener("click", () => {
  stopCamera();
  $("convite").hidden = false;
  $("convite").classList.remove("embaixo");
  $("convite").querySelector("p").hidden = false;
  pen.setTransform(1, 0, 0, 1, 0, 0);
  pen.clearRect(0, 0, canvas.width, canvas.height);
  status("Câmera desligada");
});
$("ouvir").addEventListener("click", async () => {
  if (await play($("ouvir").dataset.sinal)) $("ouvir").textContent = "Ouvir de novo";
});
$("cheia").addEventListener("click", () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $("mesa").requestFullscreen?.();
});
document.addEventListener("fullscreenchange", () => {
  $("cheia").textContent = document.fullscreenElement ? "Sair da tela cheia" : "Tela cheia";
});
if (!document.fullscreenEnabled) $("cheia").hidden = true; // iPhone não oferece tela cheia

$("sinal").classList.add("vazio");
ready.then(({ info }) => {
  preloadVoices(["silencio", ...info.classes]);
  $("sinais").append(...info.classes.map((sign) => {
    const button = Object.assign(document.createElement("button"), { type: "button", textContent: capitalize(sign) });
    button.dataset.sinal = sign;
    button.setAttribute("aria-pressed", "false");
    button.addEventListener("click", () => playExample(sign));
    return button;
  }));
}).catch(() => status("Não consegui carregar o modelo. Recarregue a página."));
