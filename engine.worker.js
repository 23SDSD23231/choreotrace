/*
 * engine.worker.js — [공개 사이트 전용] 비교 엔진을 화면과 따로 도는 작업자(Web Worker)에서 돌린다.
 *
 * 화면과 같은 곳에서 돌리면 계산하는 몇 초 동안 페이지가 멈추기 때문이다. 하는 일:
 *   1) Pyodide(브라우저용 파이썬)와 numpy 를 받고, engine.zip(파이썬 코드 + 결과 파일)을 풀어 browser_server.py 를 켠다
 *   2) engine.js 가 보낸 요청을 하나씩 파이썬의 handle 로 넘긴다
 *   3) 파이썬이 "이 창들의 임베딩이 필요하다"(NeedEmbeddings)고 하면 ONNX Runtime 으로 계산해 주고 다시 부른다
 */
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
const BATCH = 32;                       // 한 번에 계산하는 창 수
let session = null, storedReady = null;

async function bytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Could not download ${url} (${res.status}).`);
  return new Uint8Array(await res.arrayBuffer());
}

async function boot() {
  const [py, zip] = await Promise.all([loadPyodide(), bytes("engine.zip")]);
  await py.loadPackage("numpy");
  py.unpackArchive(zip, "zip", { extractDir: "/app" });
  py.runPython(`import sys; sys.path.insert(0, "/app/web"); import browser_server`);
  return py;
}
const ready = boot();

/** 저장된 춤들의 임베딩: 나란히 세우기와 찾기에만 필요해서 처음 쓸 때 받는다 */
function loadStored(py) {
  return (storedReady ||= bytes("stored.npz").then((file) => {
    py.FS.writeFile("/app/stored.npz", file);
    py.runPython(`browser_server.load_stored("/app/stored.npz")`);
    py.FS.unlink("/app/stored.npz");
  }).catch((e) => { storedReady = null; throw e; }));
}

/** 창 묶음(파이썬 배열, N×40×24) → 임베딩을 계산해 파이썬의 표에 넣는다 */
async function embed(py, windows) {
  const ort = await import(ORT + "ort.wasm.min.mjs");
  if (!session) {
    ort.env.wasm.wasmPaths = ORT;
    ort.env.wasm.numThreads = 1;        // 여러 스레드는 GitHub Pages 가 보내 주지 않는 보안 머리글이 있어야 한다
    session = await ort.InferenceSession.create(await bytes("encoder.onnx"), { executionProviders: ["wasm"] });
  }
  const view = windows.getBuffer("f32"), x = view.data.slice(), n = view.shape[0], size = x.length / n;
  view.release();
  const parts = [];
  for (let i = 0; i < n; i += BATCH) {
    const m = Math.min(BATCH, n - i);
    parts.push((await session.run({ x: new ort.Tensor("float32", x.slice(i * size, (i + m) * size), [m, 40, 24]) })).z.data);
  }
  const all = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
  parts.reduce((at, p) => (all.set(p, at), at + p.length), 0);
  py.pyimport("browser_server").store_embeddings(windows, all);
}

/** 요청 하나를 파이썬의 handle 로. 글(JSON)이 오면 답이고, 배열이 오면 "이 창들의 임베딩이 필요하다"는 뜻이라 채우고 다시 부른다 */
async function run(py, kind, args) {
  const { handle } = py.pyimport("browser_server");
  for (let attempt = 0; attempt < 8; attempt++) {
    const answer = handle(kind, ...args);
    if (typeof answer === "string") return JSON.parse(answer);
    await embed(py, answer);
    answer.destroy();
  }
  throw new Error("The engine asked for the same calculation too many times.");
}

/** 요청 종류마다 파이썬 함수에 넘길 값 (browser_server.KINDS 와 짝) */
const ARGS = {
  call: (m) => [m.method, m.url, m.body || ""],
  poses: (m) => [m.xy, m.vis, m.aspect, m.name],
  npz: (m) => [m.content, m.name],
};

let queue = Promise.resolve();          // 요청은 온 순서대로 하나씩
self.onmessage = ({ data: m }) => {
  queue = queue.then(async () => {
    try {
      const py = await ready;
      if (m.kind === "call" && /^\/api\/(compare|search)/.test(m.url)) await loadStored(py);
      self.postMessage({ id: m.id, ...(await run(py, m.kind, ARGS[m.kind](m))) });
    } catch (e) {
      console.error(e);
      self.postMessage({ id: m.id, status: 500, body: { detail: "the engine in this page stopped unexpectedly. Reload the page and try again." } });
    }
  });
};
