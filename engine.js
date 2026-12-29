/*
 * engine.js — [공개 사이트 전용] 화면(index.html)과 비교 엔진(engine.worker.js)을 잇는다.
 *
 * index.html 은 원래 서버의 /api/… 주소로 묻는다. 공개 사이트에는 서버가 없으므로 그 요청을 가로채 작업자에게 보낸다.
 * 영상은 이 파일이 MediaPipe 로 읽는다. 영상도 좌표도 이 브라우저 밖으로 나가지 않고, 탭을 닫으면 사라진다.
 */
const ENGINE = (() => {
  const worker = new Worker("engine.worker.js", { type: "module" });
  const waiting = new Map();
  let nextId = 1;
  worker.onmessage = ({ data }) => { waiting.get(data.id)?.resolve(data); waiting.delete(data.id); };
  worker.onerror = () => { for (const w of waiting.values()) w.reject(new Error("the engine could not start. It needs a recent browser and an internet connection.")); waiting.clear(); };
  const ask = (message, transfer = []) => new Promise((resolve, reject) => {
    const id = nextId++;
    waiting.set(id, { resolve, reject });
    worker.postMessage({ id, ...message }, transfer);
  });
  const answerOf = ({ status, body }) => { if (status >= 300) throw new Error(body.detail); return body; };

  // /api/… 요청만 작업자에게, 나머지는 원래대로
  const realFetch = window.fetch.bind(window);
  window.fetch = async (url, options = {}) => {
    if (typeof url !== "string" || !url.startsWith("/api/")) return realFetch(url, options);
    const { status, body } = await ask({ kind: "call", method: options.method || "GET", url, body: options.body });
    return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
  };

  // ───── 영상 → 관절 좌표 ─────
  const MEDIAPIPE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.5.0";
  const JOINTS = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];     // choreotrace.MEDIAPIPE_INDICES 와 같은 순서
  const FPS = 10, MAX_SECONDS = 600;
  let vision = null;

  async function makeLandmarker() {
    vision ||= await import(`${MEDIAPIPE}/vision_bundle.mjs`);
    const files = await vision.FilesetResolver.forVisionTasks(`${MEDIAPIPE}/wasm`);
    return vision.PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: "pose_landmarker_lite.task", delegate: "CPU" }, runningMode: "VIDEO", numPoses: 1 });
  }

  const event = (target, name, ms, message) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => done(new Error(message)), ms);
    const done = (error) => { clearTimeout(timer); target.removeEventListener(name, ok); target.removeEventListener("error", bad); error ? reject(error) : resolve(); };
    const ok = () => done(), bad = () => done(new Error(message));
    target.addEventListener(name, ok); target.addEventListener("error", bad);
  });

  /** 0.1초마다 한 장면씩 찾아가 자세를 읽는다. pose.py 의 extract_pose 와 같은 규칙: 12관절, 화면 비율 좌표, 못 찾으면 NaN 과 신뢰도 0 */
  async function readPoses(file, onProgress) {
    const video = document.createElement("video"), url = URL.createObjectURL(file);
    const cannotOpen = "this browser cannot open the video. Save it as an .mp4 (H.264) file and try again.";
    video.muted = true; video.playsInline = true; video.preload = "auto";
    let landmarker = null;
    try {
      const opened = event(video, "loadeddata", 30000, cannotOpen);
      video.src = url;
      await opened;
      if (!video.videoWidth || !Number.isFinite(video.duration)) throw new Error(cannotOpen);
      if (video.duration > MAX_SECONDS) throw new Error("the video is longer than 10 minutes. Cut out the part you want to check.");
      landmarker = await makeLandmarker();
      const n = Math.max(1, Math.floor(video.duration * FPS));
      const xy = new Float32Array(n * 24).fill(NaN), vis = new Float32Array(n * 12);
      for (let k = 0; k < n; k++) {
        const time = Math.min(k / FPS + 0.001, video.duration);          // 0.001: 반올림 때문에 바로 앞 장면이 잡히지 않게
        if (Math.abs(video.currentTime - time) > 1e-4) {
          const moved = event(video, "seeked", 15000, "reading the video stalled. Try a shorter clip.");
          video.currentTime = time;
          await moved;
        }
        const found = landmarker.detectForVideo(video, k * (1000 / FPS)).landmarks[0];
        if (found) JOINTS.forEach((from, j) => {
          xy[(k * 12 + j) * 2] = found[from].x; xy[(k * 12 + j) * 2 + 1] = found[from].y;
          vis[k * 12 + j] = found[from].visibility ?? 1;
        });
        if (k % 5 === 0) onProgress(k / n);
      }
      onProgress(1);
      return { xy, vis, aspect: video.videoWidth / video.videoHeight };
    } finally {
      landmarker?.close();
      video.removeAttribute("src"); video.load();
      URL.revokeObjectURL(url);
    }
  }

  /** 파일 하나(영상 또는 .npz)를 이 브라우저 안에 더한다 */
  async function addFile(file, name, onProgress, onStart) {
    onStart();
    if (/\.npz$/i.test(file.name)) {
      const content = new Uint8Array(await file.arrayBuffer());
      return answerOf(await ask({ kind: "npz", content, name }, [content.buffer]));
    }
    const { xy, vis, aspect } = await readPoses(file, onProgress);
    return answerOf(await ask({ kind: "poses", xy, vis, aspect, name }, [xy.buffer, vis.buffer]));
  }
  return { addFile };
})();

// 첫 방문은 엔진이 켜지기까지 몇 초에서 30초쯤 걸린다. 그동안 첫 화면의 무용수가 바로 춤추게 한다 (index.html 의 playSequence)
window.addEventListener("load", async () => {
  const { a, b } = await fetch("hero.json").then((r) => r.json());
  if (heroStage) return;                 // 엔진이 먼저 켜졌으면 그대로 둔다
  const how = howToShow(a, 0, a.length, b, 0, b.length);
  playSequence({ frames: a, start: 0, len: a.length, turn: how.turnA }, { frames: b, start: 0, len: b.length, turn: how.turnB, mirror: how.flip });
});
